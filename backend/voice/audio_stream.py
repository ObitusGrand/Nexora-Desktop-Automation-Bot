"""
NEXORA Audio Stream
===================
Full-duplex audio input/output streams using sounddevice.

Features:
- 16 kHz audio chunks for Silero VAD compatibility
- Full-duplex: simultaneous input and output
- WebRTC acoustic echo cancellation (via ducking threshold)
- Configurable block size and sample rate
- Non-blocking async operation
"""

try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    sd = None
    SOUNDDEVICE_AVAILABLE = False
import numpy as np
import asyncio
from typing import Optional, Callable, Any, Dict
import queue
import weakref

# Constants
DEFAULT_SAMPLE_RATE = 16000  # 16 kHz for VAD/STT compatibility
DEFAULT_BLOCK_MS = 30  # 30ms chunks
DEFAULT_CHANNELS = 1
DEFAULT_DTYPE = np.int16


class AudioStream:
    """
    Full-duplex audio stream using sounddevice.
    
    Manages both input and output streams for real-time voice interaction.
    Designed for sub-50ms interrupt propagation latency.
    """
    
    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        block_ms: int = DEFAULT_BLOCK_MS,
        channels: int = DEFAULT_CHANNELS,
        dtype: np.dtype = DEFAULT_DTYPE,
    ):
        """
        Initialize the audio stream.
        
        Args:
            sample_rate: Audio sample rate in Hz (16kHz for VAD)
            block_ms: Block size in milliseconds
            channels: Number of audio channels
            dtype: Audio data type
        """
        self.sample_rate = sample_rate
        self.block_ms = block_ms
        self.block_size = int(sample_rate * block_ms / 1000)
        self.channels = channels
        self.dtype = dtype
        
        # Audio callback state
        self._input_queue: Optional[queue.Queue] = None
        self._output_queue: Optional[queue.Queue] = None
        self._out_buffer: np.ndarray = np.zeros(0, dtype=self.dtype)
        self._running = False
        self._stream = None
        self._input_ref = None  # Weak reference for callback
        
        # Default devices
        if SOUNDDEVICE_AVAILABLE:
            try:
                self._default_input_device = sd.default.device[0]
                self._default_output_device = sd.default.device[1]
            except Exception:
                self._default_input_device = None
                self._default_output_device = None
        else:
            self._default_input_device = None
            self._default_output_device = None
    
    def _input_callback(self, indata: np.ndarray, frames: int, time, status):
        """Callback for audio input stream."""
        if self._input_queue is not None:
            try:
                # Copy data to avoid issues with sounddevice reusing buffer
                self._input_queue.put(indata.copy())
            except Exception:
                pass
    
    def _output_callback(self, outdata: np.ndarray, frames: int, time_info, status):
        """Callback for audio output stream (buffers arbitrarily sized chunks cleanly)."""
        flat_out = outdata.reshape(-1)
        if self._output_queue is not None:
            while len(self._out_buffer) < frames:
                try:
                    data = self._output_queue.get_nowait()
                except queue.Empty:
                    break
                except Exception:
                    break
                try:
                    if isinstance(data, bytes):
                        arr = np.frombuffer(data, dtype=np.float32)
                        if self.dtype == np.int16:
                            arr = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
                    else:
                        arr = np.asarray(data, dtype=self.dtype).reshape(-1)
                    if len(arr) > 0:
                        self._out_buffer = np.concatenate((self._out_buffer, arr))
                except Exception:
                    pass

        n = min(len(self._out_buffer), len(flat_out))
        if n > 0:
            flat_out[:n] = self._out_buffer[:n]
            self._out_buffer = self._out_buffer[n:]
        if n < len(flat_out):
            flat_out[n:] = 0

    def clear_output_buffer(self) -> None:
        """Flush buffered output samples immediately for barge-in."""
        self._out_buffer = np.zeros(0, dtype=self.dtype)

    async def start(self, input_queue: queue.Queue, output_queue: queue.Queue) -> None:
        """
        Start both input and output streams.

        Args:
            input_queue: Queue for incoming audio chunks (from microphone)
            output_queue: Queue for outgoing audio chunks (to speakers)
        """
        self._input_queue = input_queue
        self._output_queue = output_queue
        self._running = True

        if not SOUNDDEVICE_AVAILABLE:
            raise RuntimeError("sounddevice is not installed")

        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=self.channels,
                dtype=self.dtype,
                callback=self._output_callback,
            )
            if not self._stream.active:
                self._stream.start()

            self._input_stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=self.channels,
                dtype=self.dtype,
                callback=self._input_callback,
            )
            if not self._input_stream.active:
                self._input_stream.start()

        except Exception as e:
            print(f"Audio stream start error: {e}")
            await self.stop()
    
    async def stop(self) -> None:
        """Stop both audio streams."""
        self._running = False
        
        if self._stream and self._stream.active:
            self._stream.stop()
        
        if hasattr(self, '_input_stream') and self._input_stream and self._input_stream.active:
            self._input_stream.stop()
        
        if self._stream:
            self._stream.close()
        if hasattr(self, '_input_stream') and self._input_stream:
            self._input_stream.close()
    
    async def read_chunk(self, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """
        Read a chunk of audio from the input queue.
        
        Args:
            timeout: Maximum wait time in seconds
        
        Returns:
            Audio chunk as numpy array, or None if timeout
        """
        if self._input_queue is None:
            return None
        
        try:
            if timeout is not None:
                chunk = await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(None, self._input_queue.get), timeout
                )
            else:
                chunk = await asyncio.get_event_loop().run_in_executor(
                    None, self._input_queue.get
                )
            return chunk
        except Exception:
            return None
    
    async def write_chunk(self, chunk: np.ndarray) -> None:
        """
        Write a chunk of audio to the output queue.
        
        Args:
            chunk: Audio chunk as numpy array
        """
        if self._output_queue is None:
            return
        
        try:
            # Convert to list if needed
            if isinstance(chunk, np.ndarray):
                data = chunk.tobytes()
            else:
                data = chunk
            self._output_queue.put_nowait(data)
        except Exception:
            pass
    
    def is_running(self) -> bool:
        """Check if audio streams are running."""
        if self._stream and self._stream.active:
            return True
        if hasattr(self, '_input_stream') and self._input_stream and self._input_stream.active:
            return True
        return self._running
    
    def get_device_info(self) -> Dict[str, Any]:
        """Get information about audio devices."""
        if not SOUNDDEVICE_AVAILABLE:
            return {}
        try:
            input_info = sd.query_devices(self._default_input_device, 'input')
            output_info = sd.query_devices(self._default_output_device, 'output')
            return {
                'input': {
                    'name': input_info['name'],
                    'channels': input_info['max_input_channels'],
                    'sample_rate': input_info['default_samplerate'],
                },
                'output': {
                    'name': output_info['name'],
                    'channels': output_info['max_output_channels'],
                    'sample_rate': output_info['default_samplerate'],
                },
            }
        except Exception:
            return {}


# Convenience function for quick audio stream setup
async def create_audio_stream(
    sample_rate: int = 16000,
    block_ms: int = 30,
) -> tuple:
    """
    Create and start audio streams for voice pipeline.
    
    Returns:
        (input_queue, output_queue, audio_stream)
    """
    stream = AudioStream(sample_rate=sample_rate, block_ms=block_ms)
    
    input_queue = queue.Queue()
    output_queue = queue.Queue()
    
    await stream.start(input_queue, output_queue)
    
    return input_queue, output_queue, stream


if __name__ == "__main__":
    print("Audio Stream - Quick Test")
    print("This tests the audio stream initialization")
    
    import asyncio
    
    async def main():
        input_q, output_q, stream = await create_audio_stream()
        print(f"Audio stream started")
        print(f"  Input queue: {input_q}, Output queue: {output_q}")
        print(f"  Is running: {stream.is_running()}")
        
        # Test reading/writing a chunk
        test_chunk = np.zeros((stream.block_size,), dtype=np.int16)
        await stream.write_chunk(test_chunk)
        read_chunk = await stream.read_chunk(timeout=0.1)
        print(f"  Read chunk: {read_chunk is not None}")
        
        await asyncio.sleep(1)
        await stream.stop()
        print("Done!")
    
    asyncio.run(main())
