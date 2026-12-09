"""
NEXORA Execution Router
=======================
Routes tasks to the appropriate execution channel.

Classifies tasks into:
- DIRECT_OS: Open folders/apps, file operations (uses OS APIs)
- BROWSER_DOM: Playwright CDP for web form automation
- VISUAL_GUI: SoM + Bezier mouse for visual UI interaction

Features:
- Keyword-based task classification
- URL detection for browser routing
- Application name detection for OS routing
- Confidence scoring for routing decisions
"""

import re
from enum import Enum
from typing import Optional, Tuple
from dataclasses import dataclass


class ExecutionChannel(Enum):
    """Execution channel for a task."""
    DIRECT_OS = "direct_os"
    BROWSER_DOM = "browser_dom"
    VISUAL_GUI = "visual_gui"


@dataclass
class RoutingDecision:
    """Result of task routing."""
    channel: ExecutionChannel
    confidence: float
    reason: str
    parameters: dict = None
    
    def __post_init__(self):
        if self.parameters is None:
            self.parameters = {}


class ExecutionRouter:
    """
    Routes tasks to the appropriate execution channel based on content analysis.
    
    Classification rules:
    1. DIRECT_OS: Contains folder/app/file keywords, no URL
    2. BROWSER_DOM: Contains URL or web-related keywords
    3. VISUAL_GUI: Default for UI interaction tasks
    """
    
    # Keywords for DIRECT_OS routing
    OS_KEYWORDS = {
        'open', 'folder', 'file', 'launch', 'app', 'application',
        'download', 'document', 'desktop', 'picture', 'music', 'video',
        'search', 'find', 'explore', 'explorer', 'notepad', 'calculator',
        'settings', 'control panel', 'task manager', 'start menu',
    }
    
    # Keywords for BROWSER_DOM routing
    BROWSER_KEYWORDS = {
        'website', 'web', 'http', 'https', 'url', 'browser',
        'form', 'login', 'register', 'submit', 'page', 'site',
        'google', 'facebook', 'twitter', 'linkedin', 'github',
        'youtube', 'reddit', 'stackoverflow', 'wikipedia',
    }
    
    # Keywords for VISUAL_GUI routing
    GUI_KEYWORDS = {
        'click', 'type', 'scroll', 'button', 'input', 'field',
        'checkbox', 'radio', 'dropdown', 'menu', 'tab', 'window',
        'dialog', 'popup', 'modal', 'hover', 'drag', 'select',
    }
    
    # URL pattern (matches explicit protocols, www., or domain names with web TLDs — avoids matching filenames like resume.pdf)
    URL_PATTERN = re.compile(
        r'https?://[^\s]+|www\.[^\s]+|\b[a-zA-Z0-9-]+\.(?:com|org|net|io|edu|gov|dev|ai|co|in|uk|app|xyz)\b(?:/[^\s]*)?'
    )
    
    # App name patterns
    APP_PATTERNS = {
        'notepad': 'notepad',
        'calculator': 'calc',
        'chrome': 'chrome',
        'firefox': 'firefox',
        'edge': 'msedge',
        'vscode': 'code',
        'vs code': 'code',
        'visual studio code': 'code',
        'explorer': 'explorer',
        'file explorer': 'explorer',
        'task manager': 'taskmgr',
        'settings': 'ms-settings:',
        'control panel': 'control',
    }
    
    # Folder name patterns
    FOLDER_PATTERNS = {
        'downloads': 'downloads',
        'documents': 'documents',
        'desktop': 'desktop',
        'pictures': 'pictures',
        'music': 'music',
        'videos': 'videos',
    }
    
    def __init__(self):
        self._last_routing = None
    
    def classify(self, task: str, context: Optional[dict] = None) -> RoutingDecision:
        """
        Classify a task and return the routing decision.
        
        Args:
            task: Natural language task description
            context: Optional context (current URL, active app, etc.)
        
        Returns:
            RoutingDecision with channel, confidence, reason, and parameters
        """
        task_lower = task.lower()
        context = context or {}
        
        # Check for URL in task
        url_match = self.URL_PATTERN.search(task)
        if url_match:
            url = url_match.group(0)
            if not url.startswith('http'):
                url = 'https://' + url
            return RoutingDecision(
                channel=ExecutionChannel.BROWSER_DOM,
                confidence=0.95,
                reason=f"URL detected: {url}",
                parameters={'url': url}
            )
        
        # Check for app launch keywords
        for app_key, app_value in self.APP_PATTERNS.items():
            if app_key in task_lower:
                return RoutingDecision(
                    channel=ExecutionChannel.DIRECT_OS,
                    confidence=0.9,
                    reason=f"App launch detected: {app_key}",
                    parameters={'app': app_value, 'action': 'launch'}
                )
        
        # Check for folder open keywords
        for folder_key, folder_value in self.FOLDER_PATTERNS.items():
            if folder_key in task_lower and any(kw in task_lower for kw in ['open', 'show', 'navigate']):
                return RoutingDecision(
                    channel=ExecutionChannel.DIRECT_OS,
                    confidence=0.9,
                    reason=f"Folder open detected: {folder_key}",
                    parameters={'folder': folder_value, 'action': 'open'}
                )
        
        # Check for file search
        if any(kw in task_lower for kw in ['search', 'find', 'locate']) and \
           any(kw in task_lower for kw in ['file', 'folder', 'document']):
            # Extract search query
            query = self._extract_search_query(task)
            return RoutingDecision(
                channel=ExecutionChannel.DIRECT_OS,
                confidence=0.85,
                reason="File search detected",
                parameters={'query': query, 'action': 'search'}
            )
        
        # Score-based classification for ambiguous cases
        os_score = sum(1 for kw in self.OS_KEYWORDS if kw in task_lower)
        browser_score = sum(1 for kw in self.BROWSER_KEYWORDS if kw in task_lower)
        gui_score = sum(1 for kw in self.GUI_KEYWORDS if kw in task_lower)
        
        # If current context is a browser, bias toward browser routing
        if context.get('in_browser', False):
            browser_score += 2
        
        # Determine channel based on scores
        scores = {
            ExecutionChannel.DIRECT_OS: os_score,
            ExecutionChannel.BROWSER_DOM: browser_score,
            ExecutionChannel.VISUAL_GUI: gui_score,
        }
        
        max_channel = max(scores, key=scores.get)
        max_score = scores[max_channel]
        
        # If no clear winner, default to VISUAL_GUI
        if max_score == 0:
            max_channel = ExecutionChannel.VISUAL_GUI
            max_score = 1
            reason = "No clear channel match, defaulting to visual GUI"
        else:
            reason = f"Highest score: {max_channel.value} ({max_score})"
        
        # Calculate confidence based on score margin
        total_score = sum(scores.values())
        if total_score > 0:
            confidence = max_score / total_score
        else:
            confidence = 0.5
        
        return RoutingDecision(
            channel=max_channel,
            confidence=min(confidence, 0.95),
            reason=reason,
            parameters={}
        )
    
    def _extract_search_query(self, task: str) -> str:
        """Extract search query from task description."""
        # Remove common words
        stop_words = {'search', 'find', 'locate', 'for', 'file', 'files', 'folder', 'folders', 'document', 'documents'}
        words = task.lower().split()
        query_words = [w for w in words if w not in stop_words]
        return ' '.join(query_words) if query_words else task
    
    def get_channel_description(self, channel: ExecutionChannel) -> str:
        """Get a human-readable description of the channel."""
        descriptions = {
            ExecutionChannel.DIRECT_OS: "Direct OS API (os.startfile, pathlib)",
            ExecutionChannel.BROWSER_DOM: "Browser DOM (Playwright CDP)",
            ExecutionChannel.VISUAL_GUI: "Visual GUI (SoM + Bezier mouse)",
        }
        return descriptions.get(channel, "Unknown")


# Convenience function
def route_task(task: str, context: Optional[dict] = None) -> RoutingDecision:
    """
    Route a task to the appropriate execution channel.
    
    Args:
        task: Natural language task description
        context: Optional context dictionary
    
    Returns:
        RoutingDecision with channel and parameters
    """
    router = ExecutionRouter()
    return router.classify(task, context)


if __name__ == "__main__":
    print("Execution Router - Quick Test")
    
    router = ExecutionRouter()
    
    test_tasks = [
        "Open my Downloads folder",
        "Open notepad",
        "Go to google.com and search for python",
        "Click the submit button",
        "Type my email in the email field",
        "Find my resume file",
        "Navigate to github.com",
    ]
    
    for task in test_tasks:
        decision = router.classify(task)
        print(f"  '{task}'")
        print(f"    -> {decision.channel.value} (confidence: {decision.confidence:.2f})")
        print(f"       Reason: {decision.reason}")
        if decision.parameters:
            print(f"       Params: {decision.parameters}")
    
    print("\nDone!")
