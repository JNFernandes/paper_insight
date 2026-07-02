"""
Post-processor for LLM-generated code blocks.
Fixes code that was output on one line by adding proper newlines.
"""

import re


def fix_code_blocks(text: str) -> str:
    """Find all code blocks and reformat the code inside them."""
    def fix_block(match):
        lang = match.group(1) or ''
        code = match.group(2)

        if lang.lower() in ('bash', 'sh', 'shell'):
            code = _fix_bash(code)
        else:
            code = _fix_python(code)

        return f'```{lang}\n{code.strip()}\n```'

    return re.sub(r'```(\w*)\n?([\s\S]*?)```', fix_block, text)


def _fix_python(code: str) -> str:
    """Add proper newlines to squashed Python code."""
    code = code.strip()

    # if well-formatted already (many newlines relative to length) leave it
    if code.count('\n') > len(code) / 80:
        return code

    # ── Pass 1: split at statement boundaries ─────────────────────────────────

    # split multiple imports on one line: "import a import b" → separate lines
    code = re.sub(r'(?<=[^\n])\s+(import |from )', r'\n\1', code)

    # split before def/class/return/if/else/for/while/try/with/raise/assert/yield
    STARTERS = [
        'def ', 'async def ', 'class ',
        'return ', 'yield ', 'raise ',
        'if ', 'elif ', 'else:', 'else :',
        'for ', 'while ',
        'try:', 'except ', 'except:', 'finally:',
        'with ',
        'assert ',
        '# ',
    ]
    for kw in STARTERS:
        # only split if preceded by a space (not already at start of line)
        code = re.sub(r'(?<=[^\n])\s+(' + re.escape(kw) + r')', r'\n\1', code)

    # split after colon that ends a block header (def/class/if/for/etc.)
    # e.g. "def foo(): bar()" → "def foo():\n    bar()"
    code = re.sub(
        r'((?:def |class |if |elif |else|for |while |with |try|except[^:]*|finally)\s*[^:]*:)\s*(?!\n)',
        r'\1\n    ',
        code
    )

    # ── Pass 2: fix indentation ────────────────────────────────────────────────
    lines  = [l.strip() for l in code.split('\n') if l.strip()]
    result = []
    indent = 0

    for line in lines:
        # dedent before else/elif/except/finally
        if re.match(r'^(else:|elif |except[: ]|except$|finally:)', line):
            indent = max(0, indent - 1)

        result.append('    ' * indent + line)

        # indent after block-opening colon
        if line.endswith(':') and not line.startswith('#'):
            indent += 1

        # dedent after terminating statements
        if re.match(r'^(return |raise |pass$|break$|continue$)', line):
            indent = max(0, indent - 1)

    return '\n'.join(result)


def _fix_bash(code: str) -> str:
    """Add newlines to squashed bash code."""
    code = code.strip()
    if '\n' in code and code.count('\n') > 2:
        return code

    # split on common bash command starters
    BASH_CMDS = ['pip ', 'conda ', 'git ', 'cd ', 'python ', 'wget ',
                 'curl ', 'mkdir ', 'cp ', 'mv ', 'export ', 'echo ']
    for cmd in BASH_CMDS:
        code = re.sub(r'(?<=[^\n])\s+(' + re.escape(cmd) + r')', r'\n\1', code)

    code = code.replace(' && ', ' \\\n    && ')
    return code.strip()