"""Read live progress from existing logs; no model imports or artifact writes."""
import json
import re
import time
from pathlib import Path

ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
EPOCH = re.compile(r'Epoch\s+(\d+)/(\d+)\s*\|\s*loss=([^ |]+)(?:\s+\([^)]*\))?\s*\|\s*best=([^ |]+)\s*\|\s*lr=([^ |]+)')


def tail_text(path, limit=65536, offset=0):
    try:
        with Path(path).open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(offset if offset <= size else 0, size - limit, 0))
            text = stream.read(limit).decode('utf-8', errors='replace')
        return ANSI.sub('', text).replace('\r', '\n'), max(0, time.time() - Path(path).stat().st_mtime)
    except OSError:
        return '', None


def compact(line):
    # Strip the visual bar, preserve epoch/batch count, rate, ETA and batch loss.
    line = re.sub(r'(\d+%)\|[^|]*\|', r'\1 ', line)
    return ' '.join(line.split())[:300]


def read_progress(path, *, offset=0, history_path=None):
    text, age = tail_text(path, offset=offset)
    phase, progress, summary = 'startup', 'Waiting for worker output', ''
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = EPOCH.search(line)
        if match:
            epoch, total, loss, best, lr = match.groups()
            summary = f'last finished epoch={epoch}/{total} loss={loss} best={best} lr={lr}'
            phase, progress = 'training', compact(line)
        elif re.search(r'Epoch\s+\d+/\d+\s*:', line):
            phase, progress = 'training', compact(line)
        elif line.startswith('Calibrating:') or line.startswith('[Step 1] Calibrating'):
            phase, progress = 'calibration', compact(line)
        elif line.startswith(('[Convert]', '[Step 2]')):
            phase, progress = 'conversion', compact(line)
        elif line.startswith('Scoring:'):
            phase, progress = 'prediction', compact(line)
        elif line.startswith('[Predict]'):
            phase, progress = 'prediction', compact(line)
        elif line.startswith('[Train]'):
            phase, progress = 'training', compact(line)
        elif line.startswith('[worker invocation]'):
            phase, progress, summary = 'preparing/resuming', compact(line), ''
        elif line.startswith(('[Data]', '[Embed]', '[resume]', '[restart]')):
            phase, progress = 'preparing/resuming', compact(line)
        elif 'Traceback (most recent call last)' in line or line.startswith(('RuntimeError:', 'KeyboardInterrupt')):
            phase, progress = 'error/interrupted', compact(line)
        elif ('completed!' in line or 'Training complete.' in line or '[Early stop]' in line
              or line.startswith('[Done]') or 'Distillation training complete.' in line):
            phase, progress = 'finishing', compact(line)
    # A large batch-progress tail may no longer include the previous epoch line.
    if not summary and history_path is not None:
        try:
            epochs = json.loads(Path(history_path).read_text()).get('epochs', [])
            if epochs:
                last = epochs[-1]
                summary = (f"last logged epoch={last.get('epoch')} loss={last.get('train_loss')} "
                           f"best={last.get('best_loss')} lr={last.get('lr')}")
        except (OSError, ValueError, AttributeError, TypeError):
            pass  # The existing logger can be mid-write; try again next refresh.
    return dict(phase=phase, progress=progress, summary=summary, log_age=age)


def progress_lines(name, path, *, pid=None, offset=0, history_path=None):
    info = read_progress(path, offset=offset, history_path=history_path)
    age = 'NA' if info['log_age'] is None else f"{info['log_age']:.0f}s"
    label = name + (f' pid={pid}' if pid is not None else '')
    lines = [f"{label} [{info['phase']}; log age={age}]", '  ' + info['progress']]
    if info['summary']:
        lines.append('  ' + info['summary'])
    return lines
