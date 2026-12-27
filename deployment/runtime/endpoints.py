"""Resolve policy URLs while preserving notebook reverse-proxy prefixes."""

from urllib.parse import urlsplit, urlunsplit


def websocket_url(host, port=10100, suffix=''):
    """Accept a host or complete HTTP(S)/WS(S) base URL; append a relative path."""
    value = str(host).strip()
    if '://' not in value:
        value = f'ws://{value}:{int(port)}'
    parsed = urlsplit(value)
    if (parsed.scheme not in {'http', 'https', 'ws', 'wss'} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError('Expected a credential-free HTTP(S)/WS(S) base URL without query or fragment')
    if suffix.startswith('/') or '..' in suffix.split('/'):
        raise ValueError('Endpoint suffix must be relative')
    scheme = {'http': 'ws', 'https': 'wss'}.get(parsed.scheme, parsed.scheme)
    return urlunsplit((scheme, parsed.netloc, parsed.path.rstrip('/') + '/' + suffix, '', ''))
