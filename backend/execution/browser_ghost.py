"""
NEXORA Browser Ghost
=====================
Playwright CDP (Chrome DevTools Protocol) attach for background form automation.

Features:
- Attach to existing Chrome/Edge browser via CDP
- Background form filling without stealing focus
- DOM-based element interaction (faster than visual)
- Cookie/session reuse from existing browser

Note: Requires Playwright to be installed and a browser running with
--remote-debugging-port=9222 flag.
"""

import asyncio
from typing import Optional, List, Dict, Any

# Playwright is an optional dependency
_playwright = None
_playwright_available = False

try:
    from playwright.async_api import async_playwright, Page, Browser, BrowserContext
    _playwright_available = True
except ImportError:
    _playwright_available = False


class BrowserGhost:
    """
    Browser automation via Playwright CDP (Chrome DevTools Protocol).
    
    Attaches to an existing browser instance for background form
    automation without stealing window focus.
    """
    
    def __init__(self, cdp_url: str = "http://127.0.0.1:9222"):
        """
        Initialize the browser ghost.
        
        Args:
            cdp_url: Chrome DevTools Protocol endpoint URL
        """
        self.cdp_url = cdp_url
        self.browser: Optional[Browser] = None
        self.context: Optional[BrowserContext] = None
        self.page: Optional[Page] = None
        self._playwright = None
        self._connected = False
    
    @property
    def is_available(self) -> bool:
        """Check if Playwright is available."""
        return _playwright_available

    @property
    def is_connected(self) -> bool:
        """Check if connected to an active browser page."""
        return self._connected and self.page is not None
    
    async def connect(self) -> bool:
        """
        Connect to an existing browser via CDP.
        
        Returns:
            True if connected successfully, False otherwise
        """
        if not _playwright_available:
            print("Playwright not installed. Install with: pip install playwright")
            return False
        
        try:
            from playwright.async_api import async_playwright
            
            self._playwright = await async_playwright().start()
            self.browser = await self._playwright.chromium.connect_over_cdp(self.cdp_url)
            
            # Get the default context and page
            contexts = self.browser.contexts
            if contexts:
                self.context = contexts[0]
                pages = self.context.pages
                if pages:
                    self.page = pages[0]
            
            self._connected = True
            print(f"Connected to browser via CDP: {self.cdp_url}")
            return True
            
        except Exception as e:
            print(f"Failed to connect to browser: {e}")
            self._connected = False
            return False
    
    async def disconnect(self) -> None:
        """Disconnect from the browser."""
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self._connected = False
    
    async def navigate(self, url: str) -> bool:
        """
        Navigate to a URL.
        
        Args:
            url: URL to navigate to
        
        Returns:
            True if successful, False otherwise
        """
        if not self._connected or not self.page:
            return False
        
        try:
            await self.page.goto(url, wait_until='domcontentloaded')
            return True
        except Exception as e:
            print(f"Navigation failed: {e}")
            return False
    
    async def fill_form(self, field_values: Dict[str, str]) -> bool:
        """
        Fill form fields (inputs, textareas, selects, checkboxes, radios) with given values.

        Args:
            field_values: Dictionary mapping field selectors to values

        Returns:
            True if all fields filled successfully, False otherwise
        """
        if not self._connected or not self.page:
            return False

        try:
            for selector, value in field_values.items():
                el_type = await self.page.eval_on_selector(
                    selector,
                    "el => (el.tagName === 'SELECT' ? 'select' : (el.type || 'text').toLowerCase())",
                )
                if el_type == "select":
                    try:
                        await self.page.select_option(selector, label=value)
                    except Exception:
                        await self.page.select_option(selector, value=value)
                elif el_type in ("checkbox", "radio"):
                    truthy = str(value).lower() in ("true", "1", "yes", "on", "checked")
                    if el_type == "radio" or truthy:
                        await self.page.check(selector)
                    else:
                        await self.page.uncheck(selector)
                else:
                    await self.page.fill(selector, value)
            return True
        except Exception as e:
            print(f"Form fill failed: {e}")
            return False
    
    async def click_element(self, selector: str) -> bool:
        """
        Click an element by selector.
        
        Args:
            selector: CSS selector for the element
        
        Returns:
            True if successful, False otherwise
        """
        if not self._connected or not self.page:
            return False
        
        try:
            await self.page.click(selector)
            return True
        except Exception as e:
            print(f"Click failed: {e}")
            return False
    
    async def get_page_title(self) -> Optional[str]:
        """Get the current page title."""
        if not self._connected or not self.page:
            return None
        
        try:
            return await self.page.title()
        except Exception:
            return None
    
    async def get_page_url(self) -> Optional[str]:
        """Get the current page URL."""
        if not self._connected or not self.page:
            return None
        
        try:
            return self.page.url
        except Exception:
            return None
    
    async def screenshot(self, path: Optional[str] = None) -> Optional[bytes]:
        """
        Take a screenshot of the current page.
        
        Args:
            path: Optional path to save screenshot
        
        Returns:
            Screenshot bytes, or None if failed
        """
        if not self._connected or not self.page:
            return None
        
        try:
            screenshot = await self.page.screenshot(path=path)
            return screenshot
        except Exception as e:
            print(f"Screenshot failed: {e}")
            return None
    
    async def evaluate_js(self, script: str) -> Any:
        """
        Evaluate JavaScript in the page context.
        
        Args:
            script: JavaScript code to evaluate
        
        Returns:
            Result of evaluation, or None if failed
        """
        if not self._connected or not self.page:
            return None
        
        try:
            return await self.page.evaluate(script)
        except Exception as e:
            print(f"JS evaluation failed: {e}")
            return None
    
    async def wait_for_selector(self, selector: str, timeout: int = 5000) -> bool:
        """
        Wait for an element to appear.
        
        Args:
            selector: CSS selector
            timeout: Timeout in milliseconds
        
        Returns:
            True if element appeared, False otherwise
        """
        if not self._connected or not self.page:
            return False
        
        try:
            await self.page.wait_for_selector(selector, timeout=timeout)
            return True
        except Exception:
            return False
    
    async def get_form_fields(self) -> List[Dict[str, Any]]:
        """
        Get all form fields on the current page.
        
        Returns:
            List of form field info dictionaries
        """
        if not self._connected or not self.page:
            return []
        
        try:
            fields = await self.page.evaluate("""
                () => {
                    const inputs = document.querySelectorAll('input, textarea, select');
                    return Array.from(inputs).map(el => ({
                        tag: el.tagName.toLowerCase(),
                        type: el.type || 'text',
                        name: el.name || '',
                        id: el.id || '',
                        placeholder: el.placeholder || '',
                        label: el.labels ? (el.labels[0]?.textContent || '') : '',
                        value: el.value || '',
                        selector: el.id ? '#' + el.id : (el.name ? '[name="' + el.name + '"]' : ''),
                    }));
                }
            """)
            return fields or []
        except Exception as e:
            print(f"Failed to get form fields: {e}")
            return []


# Convenience function for quick browser automation
async def quick_navigate(url: str, cdp_url: str = "http://127.0.0.1:9222") -> bool:
    """
    Quickly navigate to a URL using CDP.
    
    Args:
        url: URL to navigate to
        cdp_url: CDP endpoint URL
    
    Returns:
        True if successful, False otherwise
    """
    ghost = BrowserGhost(cdp_url=cdp_url)
    if await ghost.connect():
        result = await ghost.navigate(url)
        await ghost.disconnect()
        return result
    return False


if __name__ == "__main__":
    async def main():
        print("Browser Ghost - Quick Test")
        ghost = BrowserGhost()
        
        if not ghost.is_available:
            print("Playwright not installed. Install with: pip install playwright")
            return
        
        if await ghost.connect():
            title = await ghost.get_page_title()
            url = await ghost.get_page_url()
            print(f"Connected! Page: {title}")
            print(f"URL: {url}")
            await ghost.disconnect()
        else:
            print("Could not connect. Make sure Chrome is running with --remote-debugging-port=9222")
    
    asyncio.run(main())
