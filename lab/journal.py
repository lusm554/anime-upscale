"""Append one public team event or show an iteration's chronological record."""

import argparse
import datetime
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
ROLES = ('Coordinator', 'Researcher', 'Engineer', 'Verifier',
         'EngineerA', 'EngineerB', 'EngineerC', 'VerifierA', 'VerifierB', 'VerifierC')
KINDS = ('start', 'hypothesis', 'handoff', 'run', 'block', 'review', 'decision', 'commit')


def folder(iteration):
    """Keep one directory per numbered iteration."""
    if not re.fullmatch(r'[0-9]{2,6}', iteration):
        raise ValueError('Expected iteration ID, e.g. 02')
    return ROOT / 'events' / iteration


def append_event(iteration, role, kind, message, target=None, artifact=None):
    """Append to the sender's file. HEAD is the observed revision at log time."""
    directory = folder(iteration)
    if role not in ROLES or kind not in KINDS or target not in (*ROLES, None):
        raise ValueError('Unknown role or event')
    if not message.strip() or '\n' in message:
        raise ValueError('Expected one nonempty line')
    if artifact and (Path(artifact).is_absolute() or '..' in Path(artifact).parts):
        raise ValueError('Expected a lab-relative artifact')
    head = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    event = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 iteration=iteration, role=role, kind=kind, target=target,
                 message=message, artifact=artifact, head=head)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'{role}.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + '\n')


def timeline(iteration):
    """Show reconstructed events first, then UTC events from every role."""
    events = []
    for path in folder(iteration).glob('*.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            events.append(json.loads(line))
    if not events:
        raise ValueError('No events')
    return sorted(events, key=lambda e: (e['utc'] or '', e.get('sequence', 0)))


def main():
    """Write or read the team journal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('iteration')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('show')
    add = commands.add_parser('add')
    add.add_argument('role', choices=ROLES)
    add.add_argument('kind', choices=KINDS)
    add.add_argument('message')
    add.add_argument('--to', choices=ROLES)
    add.add_argument('--file')
    args = parser.parse_args()
    if args.command == 'show':
        for event in timeline(args.iteration):
            print(json.dumps(event, ensure_ascii=False))
    else:
        append_event(args.iteration, args.role, args.kind, args.message,
                     args.to, args.file)


if __name__ == '__main__':
    main()
