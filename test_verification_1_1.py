"""
Verification Gate 1.1 Test Script
=================================
Tests WebSocket connection and Ctrl+Shift+Space panic switch interrupt propagation.
Target: <20ms interrupt propagation latency.
"""

import asyncio
import json
import time
import sys
import os
from datetime import datetime

import websockets

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
# Add backend to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.config import settings


async def test_websocket_connection():
    """Test basic WebSocket connection and authentication."""
    print("\n" + "=" * 60)
    print("TEST 1: WebSocket Connection & Authentication")
    print("=" * 60)

    uri = f"ws://{settings.host}:{settings.port}/ws/agent?token={settings.session_token}"

    try:
        async with websockets.connect(uri) as websocket:
            # Receive welcome message
            welcome = await asyncio.wait_for(websocket.recv(), timeout=5.0)
            welcome_data = json.loads(welcome)
            print(f"✓ Connected successfully")
            print(f"  Client ID: {welcome_data.get('client_id')}")
            print(f"  Server State: {welcome_data.get('state')}")
            print(f"  Protocol Version: {welcome_data.get('protocol_version')}")

            # Test ping/pong
            ping_msg = {"type": "ping", "timestamp": time.time()}
            await websocket.send(json.dumps(ping_msg))

            pong = await asyncio.wait_for(websocket.recv(), timeout=2.0)
            pong_data = json.loads(pong)
            latency = (time.time() - pong_data.get("server_time", time.time())) * 1000
            print(f"✓ Ping/Pong works (latency: {latency:.2f}ms)")

            # Test state request
            state_req = {"type": "state_request"}
            await websocket.send(json.dumps(state_req))

            state_resp = await asyncio.wait_for(websocket.recv(), timeout=2.0)
            state_data = json.loads(state_resp)
            print(f"✓ State request works: {state_data.get('state')}")

            return True

    except Exception as e:
        print(f"✗ Connection failed: {e}")
        return False


async def test_interrupt_propagation_latency():
    """Test panic switch interrupt propagation latency."""
    print("\n" + "=" * 60)
    print("TEST 2: Panic Switch Interrupt Propagation Latency")
    print("=" * 60)
    print("This test requires manual triggering of Ctrl+Shift+Space")
    print("Press Ctrl+Shift+Space when prompted...")

    uri = f"ws://{settings.host}:{settings.port}/ws/agent?token={settings.session_token}"

    latencies = []

    try:
        async with websockets.connect(uri) as websocket:
            # Consume welcome message
            await websocket.recv()

            for i in range(3):
                print(f"\n  Trial {i+1}/3: Press Ctrl+Shift+Space NOW...")
                trigger_time = time.time()

                # Wait for interrupt message
                try:
                    msg = await asyncio.wait_for(websocket.recv(), timeout=10.0)
                    receive_time = time.time()
                    data = json.loads(msg)

                    if data.get("type") == "interrupt" and data.get("source") == "panic_hotkey":
                        latency = (receive_time - trigger_time) * 1000
                        latencies.append(latency)
                        print(f"  ✓ Interrupt received in {latency:.2f}ms")
                        print(f"     Message: {data.get('message')}")

                        # Clear interrupt for next trial
                        await websocket.send(json.dumps({"type": "interrupt_clear"}))
                        await asyncio.sleep(0.5)
                    else:
                        print(f"  ✗ Unexpected message: {data}")
                        return False

                except asyncio.TimeoutError:
                    print(f"  ✗ Timeout - no interrupt received within 10 seconds")
                    return False

            # Calculate statistics
            avg_latency = sum(latencies) / len(latencies)
            max_latency = max(latencies)
            min_latency = min(latencies)

            print(f"\n  Results:")
            print(f"    Average latency: {avg_latency:.2f}ms")
            print(f"    Min latency: {min_latency:.2f}ms")
            print(f"    Max latency: {max_latency:.2f}ms")

            # Verification gate: <20ms
            if max_latency < 20:
                print(f"\n  ✓ PASS: All interrupts propagated in <20ms")
                return True
            else:
                print(f"\n  ✗ FAIL: Max latency {max_latency:.2f}ms exceeds 20ms threshold")
                return False

    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


async def test_state_broadcast():
    """Test that state changes are broadcast to all clients."""
    print("\n" + "=" * 60)
    print("TEST 3: State Change Broadcasting")
    print("=" * 60)

    uri = f"ws://{settings.host}:{settings.port}/ws/agent?token={settings.session_token}"

    try:
        # Connect two clients
        async with websockets.connect(uri) as ws1, websockets.connect(uri) as ws2:
            await ws1.recv()  # welcome
            await ws2.recv()  # welcome

            print("✓ Two clients connected")

            # Trigger interrupt from client 1 (simulate panic)
            # Note: In real scenario, this comes from the interrupt bus
            # For this test, we'll just verify both receive the same interrupt
            # when we trigger it via hotkey

            print("  Press Ctrl+Shift+Space to trigger broadcast test...")
            await asyncio.sleep(1)

            # Both should receive interrupt
            msg1 = await asyncio.wait_for(ws1.recv(), timeout=10.0)
            msg2 = await asyncio.wait_for(ws2.recv(), timeout=10.0)

            data1 = json.loads(msg1)
            data2 = json.loads(msg2)

            if data1.get("type") == "interrupt" and data2.get("type") == "interrupt":
                print("✓ Both clients received interrupt broadcast")
                return True
            else:
                print(f"✗ Unexpected messages: {data1}, {data2}")
                return False

    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False


async def test_rest_endpoints():
    """Test REST endpoints."""
    print("\n" + "=" * 60)
    print("TEST 4: REST Endpoints")
    print("=" * 60)

    import aiohttp

    base_url = f"http://{settings.host}:{settings.port}"
    headers = {"Authorization": f"Bearer {settings.session_token}"}

    try:
        async with aiohttp.ClientSession() as session:
            # Health check
            async with session.get(f"{base_url}/health") as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"✓ Health check: {data.get('status')}")
                    print(f"  State: {data.get('state')}")
                    print(f"  Connections: {data.get('connections')}")
                else:
                    print(f"✗ Health check failed: {resp.status}")
                    return False

            # Config
            async with session.get(f"{base_url}/config", headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"✓ Config endpoint works")
                    print(f"  VLM Provider: {data.get('vlm_provider')}")
                    print(f"  CUDA: {data.get('cuda_available')}")
                else:
                    print(f"✗ Config failed: {resp.status}")
                    return False

            # Trigger panic via REST
            async with session.post(f"{base_url}/interrupt/panic", headers=headers) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    print(f"✓ Panic trigger via REST: {data.get('message')}")
                else:
                    print(f"✗ Panic trigger failed: {resp.status}")
                    return False

            return True

    except Exception as e:
        print(f"✗ REST test failed: {e}")
        return False


async def run_all_tests():
    """Run all verification tests."""
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║         NEXORA Verification Gate 1.1 Test Suite             ║")
    print("║   Environment & FastAPI WebSocket Skeleton                  ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    # Check if server is running
    print(f"\nTarget server: ws://{settings.host}:{settings.port}")
    print(f"Session token: {settings.session_token[:8]}...")

    results = []

    # Test 1: WebSocket connection
    results.append(("WebSocket Connection", await test_websocket_connection()))

    # Test 2: Interrupt latency (manual)
    print("\n  [Manual step required for interrupt latency test]")
    run_latency = input("  Run interrupt latency test? (y/n): ").strip().lower()
    if run_latency == 'y':
        results.append(("Interrupt Latency", await test_interrupt_propagation_latency()))
    else:
        print("  Skipped interrupt latency test")
        results.append(("Interrupt Latency", None))

    # Test 3: State broadcast
    run_broadcast = input("  Run state broadcast test? (y/n): ").strip().lower()
    if run_broadcast == 'y':
        results.append(("State Broadcast", await test_state_broadcast()))
    else:
        print("  Skipped state broadcast test")
        results.append(("State Broadcast", None))

    # Test 4: REST endpoints
    results.append(("REST Endpoints", await test_rest_endpoints()))

    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION GATE 1.1 RESULTS")
    print("=" * 60)

    all_passed = True
    for name, result in results:
        if result is None:
            status = "SKIPPED"
        elif result:
            status = "✓ PASS"
        else:
            status = "✗ FAIL"
            all_passed = False
        print(f"  {name}: {status}")

    print("=" * 60)
    if all_passed:
        print("✓ VERIFICATION GATE 1.1: PASSED")
        print("  Ready to proceed to Subphase 1.2")
    else:
        print("✗ VERIFICATION GATE 1.1: FAILED")
        print("  Fix issues before proceeding")

    return all_passed


if __name__ == "__main__":
    asyncio.run(run_all_tests())