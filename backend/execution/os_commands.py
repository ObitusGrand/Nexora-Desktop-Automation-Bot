"""
NEXORA OS Commands
==================
Direct OS-level commands for file/folder operations.

Uses os.startfile(), pathlib, and Windows Search indexing for fast,
reliable execution without visual UI hunting.

Features:
- Open folders/files directly via os.startfile()
- Launch applications by name
- Search files via Windows Search indexing
- Open URLs in default browser
- Run shell commands
"""

import os
import subprocess
import shutil
from pathlib import Path
from typing import Optional, List


class OSCommandExecutor:
    """
    Direct OS command executor for file/folder operations.
    
    Routes commands directly to OS APIs rather than visually searching
    the desktop for folder icons.
    """
    
    def __init__(self):
        self._windows_search_available_cache: Optional[bool] = None
        self._start_menu_cache: Optional[dict[str, Path]] = None

    @property
    def _windows_search_available(self) -> bool:
        """Lazily check whether Windows Search service is running."""
        if self._windows_search_available_cache is None:
            self._windows_search_available_cache = self._check_windows_search()
        return self._windows_search_available_cache
    
    def _check_windows_search(self) -> bool:
        """Check if Windows Search indexing is available."""
        try:
            # Try to query Windows Search
            result = subprocess.run(
                ['powershell', '-Command', 
                 'Get-Service -Name "WSearch" -ErrorAction SilentlyContinue'],
                capture_output=True, text=True, timeout=5
            )
            return 'Running' in result.stdout
        except Exception:
            return False
    
    def open_folder(self, folder_path: str) -> bool:
        """
        Open a folder in Windows Explorer.
        
        Args:
            folder_path: Path to the folder (absolute or relative)
        
        Returns:
            True if successful, False otherwise
        """
        try:
            path = Path(folder_path).expanduser().resolve()
            if not path.exists():
                # Try common folders
                if path.name.lower() in ['downloads', 'documents', 'desktop', 'pictures']:
                    path = Path.home() / path.name
                if not path.exists():
                    return False
            
            os.startfile(str(path))
            return True
        except Exception as e:
            print(f"Failed to open folder {folder_path}: {e}")
            return False
    
    def open_file(self, file_path: str) -> bool:
        """
        Open a file with its default application.
        
        Args:
            file_path: Path to the file
        
        Returns:
            True if successful, False otherwise
        """
        try:
            path = Path(file_path).expanduser().resolve()
            if not path.exists():
                return False
            
            os.startfile(str(path))
            return True
        except Exception as e:
            print(f"Failed to open file {file_path}: {e}")
            return False
    
    def open_url(self, url: str) -> bool:
        """
        Open a URL in the default browser.
        
        Args:
            url: URL to open
        
        Returns:
            True if successful, False otherwise
        """
        try:
            cleaned = (url or "").strip()
            if not cleaned:
                return False
            if not cleaned.startswith(("http://", "https://")):
                if "://" in cleaned:
                    return False
                cleaned = "https://" + cleaned
            os.startfile(cleaned)
            return True
        except Exception as e:
            print(f"Failed to open URL {url}: {e}")
            return False
    
    def _get_start_menu_apps(self) -> dict[str, Path]:
        """Lazily index Windows Start Menu shortcuts for fast app launching."""
        if self._start_menu_cache is not None:
            return self._start_menu_cache
        apps: dict[str, Path] = {}
        roots = [
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("PROGRAMDATA", "C:\\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for root in roots:
            if not root.exists():
                continue
            try:
                for item in root.rglob("*.lnk"):
                    key = item.stem.lower().strip()
                    apps.setdefault(key, item)
            except Exception:
                pass
        self._start_menu_cache = apps
        return apps

    def launch_app(self, app_name: str) -> bool:
        """
        Launch an application by name.
        
        Tries multiple methods:
        1. os.startfile with the app name (Windows app resolver / URI schemes)
        2. Cached Windows Start Menu shortcuts (.lnk)
        3. Common installation paths
        4. Executable on PATH via shutil.which
        
        Args:
            app_name: Name of the application (e.g., "notepad", "chrome")
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Method 1: Try os.startfile (works for registered apps & URI schemes like ms-settings:)
            try:
                os.startfile(app_name)
                return True
            except Exception:
                pass

            # Method 2: Windows Start Menu shortcut lookup
            key = app_name.lower().strip()
            shortcuts = self._get_start_menu_apps()
            if key in shortcuts:
                os.startfile(str(shortcuts[key]))
                return True
            for sc_name, sc_path in shortcuts.items():
                if key in sc_name:
                    os.startfile(str(sc_path))
                    return True
            
            # Method 3: Try common paths
            common_paths = [
                Path(os.environ.get('PROGRAMFILES', 'C:\\Program Files')) / app_name,
                Path(os.environ.get('PROGRAMFILES(X86)', 'C:\\Program Files (x86)')) / app_name,
                Path(os.environ.get('LOCALAPPDATA', '')) / app_name,
                Path(os.environ.get('APPDATA', '')) / app_name,
            ]
            
            for path in common_paths:
                if path.exists():
                    os.startfile(str(path))
                    return True
            
            # Method 4: Executable on PATH
            exe = shutil.which(app_name)
            if exe:
                subprocess.Popen([exe])
                return True
            
            return False
        except Exception as e:
            print(f"Failed to launch app {app_name}: {e}")
            return False
    
    def search_files(self, query: str, max_results: int = 20) -> List[Path]:
        """
        Search for files using Windows Search indexing.
        
        Args:
            query: Search query (file name or content)
            max_results: Maximum number of results to return
        
        Returns:
            List of Path objects matching the query
        """
        results = []
        
        if not self._windows_search_available:
            # Fallback: recursive directory search (slow)
            return self._fallback_search(query, max_results)
        
        try:
            # Escape single quotes for safe PowerShell interpolation
            safe_query = query.replace("'", "''")
            ps_command = f"""
            $query = '{safe_query}'
            $search = New-Object -ComObject WScript.Shell
            $folder = $search.SpecialFolders("MyDocuments")
            Get-ChildItem -Path "$folder" -Recurse -Filter "*$query*" -ErrorAction SilentlyContinue | Select-Object -First {int(max_results)} -ExpandProperty FullName
            """
            
            result = subprocess.run(
                ['powershell', '-Command', ps_command],
                capture_output=True, text=True, timeout=10
            )
            
            for line in result.stdout.strip().split('\n'):
                line = line.strip()
                if line:
                    results.append(Path(line))
            
            return results[:max_results]
        except Exception as e:
            print(f"Windows Search failed: {e}")
            return self._fallback_search(query, max_results)
    
    def _fallback_search(self, query: str, max_results: int = 20) -> List[Path]:
        """
        Fallback file search using pathlib (slower, no indexing).
        
        Searches common directories for files matching the query.
        """
        results = []
        query_lower = query.lower()
        
        search_dirs = [
            Path.home() / 'Downloads',
            Path.home() / 'Documents',
            Path.home() / 'Desktop',
            Path.home() / 'Pictures',
        ]
        
        for search_dir in search_dirs:
            if not search_dir.exists():
                continue
            
            try:
                for path in search_dir.rglob('*'):
                    if query_lower in path.name.lower():
                        results.append(path)
                        if len(results) >= max_results:
                            return results
            except PermissionError:
                continue
        
        return results
    
    def get_common_folder(self, folder_name: str) -> Optional[Path]:
        """
        Get the path to a common Windows folder.
        
        Args:
            folder_name: Name of folder ('downloads', 'documents', 'desktop', 'pictures')
        
        Returns:
            Path to the folder, or None if not found
        """
        folder_map = {
            'downloads': 'Downloads',
            'documents': 'Documents',
            'desktop': 'Desktop',
            'pictures': 'Pictures',
            'music': 'Music',
            'videos': 'Videos',
        }
        
        name = folder_map.get(folder_name.lower(), folder_name)
        path = Path.home() / name
        
        if path.exists():
            return path
        return None
    
    def run_command(self, command: str, cwd: Optional[str] = None) -> tuple:
        """
        Run a shell command and return (return_code, stdout, stderr).
        
        Args:
            command: Command to run
            cwd: Working directory
        
        Returns:
            Tuple of (return_code, stdout, stderr)
        """
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=cwd,
                timeout=30
            )
            return (result.returncode, result.stdout, result.stderr)
        except subprocess.TimeoutExpired:
            return (-1, "", "Command timed out")
        except Exception as e:
            return (-1, "", str(e))


# Convenience functions
def open_downloads() -> bool:
    """Open the Downloads folder."""
    executor = OSCommandExecutor()
    return executor.open_folder(str(Path.home() / 'Downloads'))


def open_documents() -> bool:
    """Open the Documents folder."""
    executor = OSCommandExecutor()
    return executor.open_folder(str(Path.home() / 'Documents'))


def open_desktop() -> bool:
    """Open the Desktop folder."""
    executor = OSCommandExecutor()
    return executor.open_folder(str(Path.home() / 'Desktop'))


def search_for_file(query: str, max_results: int = 20) -> List[Path]:
    """Search for files matching the query."""
    executor = OSCommandExecutor()
    return executor.search_files(query, max_results)


if __name__ == "__main__":
    print("OS Commands - Quick Test")
    executor = OSCommandExecutor()
    
    print(f"Windows Search available: {executor._windows_search_available}")
    
    # Test open folder
    downloads = executor.get_common_folder('downloads')
    print(f"Downloads folder: {downloads}")
    
    # Test search
    results = executor.search_files('*.py', max_results=5)
    print(f"Found {len(results)} Python files")
    for r in results[:3]:
        print(f"  {r}")
    
    print("Done!")
