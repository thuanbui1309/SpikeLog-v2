"""Refresh a terminal screen without wrapping into scrollback."""
from contextlib import contextmanager
import os
import shutil
import unicodedata


def fit_line(text, width):
    result, used = [], 0
    for char in text:
        size = 0 if unicodedata.combining(char) else (2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1)
        if used + size > width:
            break
        result.append(char)
        used += size
    return ''.join(result)


def frame(text, columns, rows):
    # Avoid the terminal's final column/row so auto-wrap never scrolls the frame.
    width, height = max(1, columns - 1), max(1, rows - 1)
    lines = [line for line in text.splitlines() if line]
    if len(lines) > height:
        lines = lines[:height - 1] + ['[Window too short: enlarge it or use --dataset / --once]']
    return '\033[H\033[2J' + '\r\n'.join(fit_line(line, width) for line in lines)


def terminal_size(stream):
    try:
        size = os.get_terminal_size(stream.fileno())
        if size.columns > 0 and size.lines > 0:
            return size
    except (AttributeError, OSError, ValueError):
        pass
    # uv/other wrappers may pipe stdout while retaining a controlling terminal.
    try:
        with open('/dev/tty', 'rb') as tty:
            size = os.get_terminal_size(tty.fileno())
            if size.columns > 0 and size.lines > 0:
                return size
    except OSError:
        pass
    return shutil.get_terminal_size((100, 30))


@contextmanager
def live_screen(stream, enabled):
    if enabled:
        stream.write('\033[?1049h\033[?25l')  # Alternate screen; hide cursor.
        stream.flush()
    try:
        def render(text):
            if enabled:
                size = terminal_size(stream)
                stream.write(frame(text, size.columns, size.lines))
            else:
                stream.write(text + '\n')
            stream.flush()
        yield render
    finally:
        if enabled:
            stream.write('\033[?25h\033[?1049l')  # Restore cursor and original screen.
            stream.flush()
