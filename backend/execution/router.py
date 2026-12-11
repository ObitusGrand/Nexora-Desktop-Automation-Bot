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
from urllib.parse import quote_plus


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
    
    # App name patterns (matched with word boundaries)
    APP_PATTERNS = {
        'notepad': 'notepad',
        'calculator': 'calc',
        'calc': 'calc',
        'chrome': 'chrome',
        'firefox': 'firefox',
        'edge': 'msedge',
        'brave': 'brave',
        'opera': 'opera',
        'vscode': 'code',
        'vs code': 'code',
        'visual studio code': 'code',
        'file explorer': 'explorer',
        'explorer': 'explorer',
        'task manager': 'taskmgr',
        'settings': 'ms-settings:',
        'control panel': 'control',
        'powershell': 'powershell',
        'terminal': 'wt',
        'cmd': 'cmd',
        'paint': 'mspaint',
        'wordpad': 'wordpad',
        'word': 'winword',
        'excel': 'excel',
        'powerpoint': 'powerpnt',
        'outlook': 'outlook',
        'teams': 'ms-teams:',
        'discord': 'discord',
        'slack': 'slack',
        'zoom': 'zoom',
        'vlc': 'vlc',
        'steam': 'steam',
        'spotify': 'spotify',
        'snipping tool': 'snippingtool',
    }

    # Named websites for instant URL opening without VLM round-trips
    SITE_PATTERNS = {
        'youtube': 'https://www.youtube.com',
        'google maps': 'https://maps.google.com',
        'google drive': 'https://drive.google.com',
        'google docs': 'https://docs.google.com',
        'google sheets': 'https://sheets.google.com',
        'google': 'https://www.google.com',
        'gmail': 'https://mail.google.com',
        'github': 'https://github.com',
        'gitlab': 'https://gitlab.com',
        'chatgpt': 'https://chat.openai.com',
        'claude': 'https://claude.ai',
        'perplexity': 'https://www.perplexity.ai',
        'reddit': 'https://www.reddit.com',
        'wikipedia': 'https://www.wikipedia.org',
        'linkedin': 'https://www.linkedin.com',
        'twitter': 'https://x.com',
        'stackoverflow': 'https://stackoverflow.com',
        'stack overflow': 'https://stackoverflow.com',
        'netflix': 'https://www.netflix.com',
        'twitch': 'https://www.twitch.tv',
        'instagram': 'https://www.instagram.com',
        'facebook': 'https://www.facebook.com',
        'whatsapp': 'https://web.whatsapp.com',
        'amazon': 'https://www.amazon.com',
        'flipkart': 'https://www.flipkart.com',
        'notion': 'https://www.notion.so',
        'figma': 'https://www.figma.com',
        'canva': 'https://www.canva.com',
        'leetcode': 'https://leetcode.com',
    }

    # Named search templates for single-step web/site searches without VLM round-trips
    SEARCH_SITE_URLS = {
        'youtube': 'https://www.youtube.com/results?search_query={q}',
        'google maps': 'https://www.google.com/maps/search/{q}',
        'google': 'https://www.google.com/search?q={q}',
        'bing': 'https://www.bing.com/search?q={q}',
        'duckduckgo': 'https://duckduckgo.com/?q={q}',
        'github': 'https://github.com/search?q={q}',
        'wikipedia': 'https://en.wikipedia.org/w/index.php?search={q}',
        'reddit': 'https://www.reddit.com/search/?q={q}',
        'stackoverflow': 'https://stackoverflow.com/search?q={q}',
        'stack overflow': 'https://stackoverflow.com/search?q={q}',
        'amazon': 'https://www.amazon.com/s?k={q}',
        'flipkart': 'https://www.flipkart.com/search?q={q}',
        'twitch': 'https://www.twitch.tv/search?term={q}',
        'perplexity': 'https://www.perplexity.ai/search?q={q}',
        'linkedin': 'https://www.linkedin.com/search/results/all/?keywords={q}',
        'twitter': 'https://x.com/search?q={q}',
        'npm': 'https://www.npmjs.com/search?q={q}',
        'pypi': 'https://pypi.org/search/?q={q}',
    }

    OPEN_INTENT_RE = re.compile(r'\b(?:open|launch|go\s+to|navigate\s+to|visit|browse|show)\b', re.IGNORECASE)
    INTERACTIVE_INTENT_RE = re.compile(r'\b(?:click|type|input|write|fill|submit|scroll|login|sign\s+in|download|select|press)\b', re.IGNORECASE)
    WEB_MODIFIER_RE = re.compile(r'\b(?:in\s+(?:a\s+)?new\s+tab|in\s+(?:the\s+)?browser|website|site|tab)\b', re.IGNORECASE)
    POST_SEARCH_ACTION_RE = re.compile(
        r';|->|\b(?:then|after|next|followed\s+by)\b'
        r'|(?:,|\band\b|&)\s*(?:click|tap|play|watch|scroll|fill|submit|login|sign\s+in|download|select|subscribe|like|comment|type|write|enter|press|wait|sleep|copy|paste|close)\b',
        re.IGNORECASE,
    )
    LOCAL_SEARCH_RE = re.compile(r'\b(?:file|files|folder|folders|document|documents|downloads|desktop|pictures|directory)\b', re.IGNORECASE)

    COMPOUND_PATTERN = re.compile(
        r'\b(?:then|and then|after|next|followed by)\b|;|->'
        r'|(?:,|\band\b|&)\s*(?:open|launch|start|run|close|input|type|write|enter|press|click|tap|select|scroll|navigate|go|search|find|fill|copy|paste|calculate|compute|wait|submit|save|send|check|clear)\b',
        re.IGNORECASE,
    )
    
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
    
    def _resolve_site_search_key(self, raw_site: str) -> Optional[str]:
        """Resolve a site name or domain (e.g. 'youtube', 'youtube.com') to a SEARCH_SITE_URLS key."""
        s = raw_site.strip().lower()
        s = re.sub(
            r'\s+in\s+(?:a\s+)?(?:new\s+tab|the\s+browser|browser|chrome|edge|firefox|brave)$',
            '',
            s,
        ).strip()
        s = re.sub(r'^(?:the\s+)?(?:website|site)\s+', '', s)
        s = re.sub(r'\s+(?:website|site|app)$', '', s).strip()
        if s in self.SEARCH_SITE_URLS:
            return s
        domain_map = {
            'www.youtube.com': 'youtube', 'youtube.com': 'youtube',
            'www.google.com': 'google', 'google.com': 'google',
            'maps.google.com': 'google maps',
            'www.bing.com': 'bing', 'bing.com': 'bing',
            'duckduckgo.com': 'duckduckgo',
            'github.com': 'github',
            'en.wikipedia.org': 'wikipedia', 'wikipedia.org': 'wikipedia',
            'www.reddit.com': 'reddit', 'reddit.com': 'reddit',
            'stackoverflow.com': 'stackoverflow',
            'www.amazon.com': 'amazon', 'amazon.com': 'amazon', 'amazon.in': 'amazon',
            'www.flipkart.com': 'flipkart', 'flipkart.com': 'flipkart',
            'www.twitch.tv': 'twitch', 'twitch.tv': 'twitch',
            'www.perplexity.ai': 'perplexity', 'perplexity.ai': 'perplexity',
            'www.linkedin.com': 'linkedin', 'linkedin.com': 'linkedin',
            'x.com': 'twitter', 'twitter.com': 'twitter',
            'npmjs.com': 'npm', 'pypi.org': 'pypi',
        }
        return domain_map.get(s)

    def _parse_site_search(self, task: str) -> Optional[dict]:
        """Parse single-intent web/site search queries into direct search URLs."""
        text = re.sub(r'[.!?]+$', '', task.strip()).strip()
        if not text or self.POST_SEARCH_ACTION_RE.search(text):
            return None

        cleaned = re.sub(r'^\s*please\s+', '', text, flags=re.IGNORECASE).strip()
        had_web_modifier = bool(self.WEB_MODIFIER_RE.search(cleaned))

        # Strip optional leading "open a new tab (and)" and trailing "in a new tab / in browser"
        cleaned = re.sub(
            r'^(?:open|launch)\s+(?:a\s+)?new\s+tab\s*(?:,?\s*and\s+)?',
            '',
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(
            r'\s*(?:,?\s*(?:and\s+open|open))?\s+in\s+(?:a\s+)?(?:new\s+tab|the\s+browser|browser|chrome|edge|firefox|brave)$',
            '',
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

        def _make_result(site_key: str, raw_query: str) -> Optional[dict]:
            q = raw_query.strip().strip('"\'').strip()
            if not q:
                return None
            url = self.SEARCH_SITE_URLS[site_key].format(q=quote_plus(q))
            return {
                'url': url,
                'action': 'open_url',
                'site': site_key,
                'query': q,
                'fast_path': True,
            }

        # 1. "search [for] <query> in/on <site>"
        m1 = re.match(
            r'^(?:search|find|look\s+up)\s+(?:for\s+)?(.+)\s+(?:on|in)\s+([a-z0-9.\s_-]+?)$',
            cleaned,
            re.IGNORECASE,
        )
        if m1:
            site_key = self._resolve_site_search_key(m1.group(2))
            if site_key:
                return _make_result(site_key, m1.group(1))

        # 2. "open/go to <site> and search [for] <query>"
        m2 = re.match(
            r'^(?:open|launch|go\s+to|navigate\s+to|visit)\s+([a-z0-9.\s_-]+?)\s*(?:,?\s*and\s+|,\s*)(?:search|find|look\s+up)\s+(?:for\s+)?(.+)$',
            cleaned,
            re.IGNORECASE,
        )
        if m2:
            site_key = self._resolve_site_search_key(m2.group(1))
            if site_key:
                return _make_result(site_key, m2.group(2))

        # 3. "on/in <site> search [for] <query>"
        m3 = re.match(
            r'^(?:on|in)\s+([a-z0-9.\s_-]+?)\s*(?:,|\s)\s*(?:search|find|look\s+up)\s+(?:for\s+)?(.+)$',
            cleaned,
            re.IGNORECASE,
        )
        if m3:
            site_key = self._resolve_site_search_key(m3.group(1))
            if site_key:
                return _make_result(site_key, m3.group(2))

        # 4. "google [for] <query>"
        m4 = re.match(r'^google\s+(?:for\s+)?(.+)$', cleaned, re.IGNORECASE)
        if m4 and not re.match(r'^(?:maps|drive|docs|sheets)\b', m4.group(1), re.IGNORECASE):
            if not self.LOCAL_SEARCH_RE.search(m4.group(1)):
                return _make_result('google', m4.group(1))

        # 5. "search [for] <query> in a new tab / in browser" (no explicit site -> Google)
        if had_web_modifier and not self.LOCAL_SEARCH_RE.search(cleaned):
            m5 = re.match(r'^(?:search|find|look\s+up)\s+(?:for\s+)?(.+)$', cleaned, re.IGNORECASE)
            if m5:
                return _make_result('google', m5.group(1))

        return None

    def classify(self, task: str, context: Optional[dict] = None) -> RoutingDecision:
        """
        Classify a task and return the routing decision.
        
        Args:
            task: Natural language task description
            context: Optional context (current URL, active app, etc.)
        
        Returns:
            RoutingDecision with channel, confidence, reason, and parameters
        """
        task = re.sub(r'[.!?]+$', '', task.strip()).strip()
        task_lower = task.lower()
        context = context or {}

        # Fast-path web/site searches (e.g. "search for cars in youtube in a new tab")
        site_search = self._parse_site_search(task)
        if site_search:
            return RoutingDecision(
                channel=ExecutionChannel.BROWSER_DOM,
                confidence=0.95,
                reason=f"Site search detected: {site_search['site']} ({site_search['query']})",
                parameters=site_search,
            )
        
        is_compound = bool(self.COMPOUND_PATTERN.search(task_lower))
        is_pure_open = (
            not is_compound
            and bool(self.OPEN_INTENT_RE.search(task_lower))
            and not bool(self.INTERACTIVE_INTENT_RE.search(task_lower))
        )

        # Check for explicit URL in task
        url_match = self.URL_PATTERN.search(task)
        if url_match:
            url = url_match.group(0)
            if not url.startswith('http'):
                url = 'https://' + url
            params = {'url': url}
            if is_pure_open:
                params['action'] = 'open_url'
            return RoutingDecision(
                channel=ExecutionChannel.BROWSER_DOM,
                confidence=0.95,
                reason=f"URL detected: {url}",
                parameters=params,
            )

        # Check for known website names (e.g. "open youtube", "open youtube in new tab")
        if is_pure_open:
            for site_key, site_url in self.SITE_PATTERNS.items():
                if re.search(rf'\b{re.escape(site_key)}\b', task_lower):
                    return RoutingDecision(
                        channel=ExecutionChannel.BROWSER_DOM,
                        confidence=0.95,
                        reason=f"Known site open detected: {site_key}",
                        parameters={'url': site_url, 'action': 'open_url'},
                    )

        # Check for single-step app launch keywords (skip when command is chained)
        if not is_compound and not self.WEB_MODIFIER_RE.search(task_lower):
            for app_key, app_value in self.APP_PATTERNS.items():
                if re.search(rf'\b{re.escape(app_key)}\b', task_lower):
                    return RoutingDecision(
                        channel=ExecutionChannel.DIRECT_OS,
                        confidence=0.9,
                        reason=f"App launch detected: {app_key}",
                        parameters={'app': app_value, 'action': 'launch'}
                    )
        
        # Check for single-step folder open keywords (skip when command is chained)
        if not is_compound:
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
        
        # Score-based classification for ambiguous cases (word-boundary safe)
        has_known_site = any(
            re.search(rf'\b{re.escape(sk)}\b', task_lower) for sk in self.SITE_PATTERNS
        )
        has_web_hint = has_known_site or bool(self.WEB_MODIFIER_RE.search(task_lower)) or any(
            re.search(rf'\b{re.escape(kw)}\b', task_lower) for kw in self.BROWSER_KEYWORDS
        )
        web_ambiguous_os = {'search', 'find', 'video', 'music', 'picture', 'open'}
        os_keywords = (
            self.OS_KEYWORDS - web_ambiguous_os
            if (has_web_hint and not self.LOCAL_SEARCH_RE.search(task_lower))
            else self.OS_KEYWORDS
        )
        os_score = sum(1 for kw in os_keywords if re.search(rf'\b{re.escape(kw)}\b', task_lower))
        browser_score = sum(1 for kw in self.BROWSER_KEYWORDS if re.search(rf'\b{re.escape(kw)}\b', task_lower))
        if has_known_site:
            browser_score += 2
        if self.WEB_MODIFIER_RE.search(task_lower):
            browser_score += 2
        gui_score = sum(1 for kw in self.GUI_KEYWORDS if re.search(rf'\b{re.escape(kw)}\b', task_lower))
        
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
