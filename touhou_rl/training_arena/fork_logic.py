"""Experimental teacher branches copied from a real, parked native process."""

import io
import json
from pathlib import Path
import uuid

from tools.rl.v906_logic_rescue import AttachedBranches
from touhou_rl.training_arena.logic import require_muted
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv
from touhou_rl.v400.gym.protocol import HarnessClient, _parse


class _ChildProcessView:
    """Observe a template-owned child without pretending it is our Popen child."""

    def __init__(self, pid):
        self.pid = pid
        self.returncode = None
        self.stderr = io.BytesIO(b'')

    def poll(self):
        try:
            state = Path(f'/proc/{self.pid}/stat').read_text().rsplit(') ', 1)[1].split()[0]
            if state != 'Z':
                return None
        except FileNotFoundError:
            pass
        self.returncode = -1
        return self.returncode


class _ForwardedClient(HarnessClient):
    def __init__(self, parent, engine, handle, pid, data):
        super().__init__(parent.binary, data, role='shadow', timeout=240)
        self.engine = engine
        self.handle = handle
        self._proc = _ChildProcessView(pid)
        self.closed = False

    def request(self, command, timeout=None):
        if self.closed:
            raise RuntimeError('fork child is closed')
        return self.engine.child(self.handle, command, timeout=timeout)

    def reset(self, **kwargs):
        raise RuntimeError('a teacher fork inherits its actual parent state; reset is not supported')

    def close(self, *, quit_timeout=30.):
        if not self.closed:
            try:
                self.engine.child_quit(self.handle)
            finally:
                self.closed = True
                self._proc = None


class ForkPhaseEnv(PhaseLogicEnv):
    """A current-state clone for teachers, with independent memory, cfg and cwd.

    Requires the separately verified private-fork build. It cannot be used by
    the ordinary natural-start acceptance runner, whose reset remains required.
    """

    def __init__(self, parent, template, run_dir):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.engine = AttachedBranches(parent)
        parent.disconnect()
        reply = _parse(self.engine.ask(f'SPAWN {int(template)}'))
        if reply.get('spawned') != '1':
            raise RuntimeError(f'actual native fork failed: {reply}')
        handle, pid = int(reply['handle']), int(reply['pid'])
        self.client = None
        self.channel = None
        self.binary, self.game = parent.binary, parent.game
        self.frames = parent.frames
        self.done = False
        self.initial_stage = parent.initial_stage
        self.token = 'touhou_fork_'+uuid.uuid4().hex
        self.entry_gameplay_frame = parent.entry_gameplay_frame
        self.reset_attempts = list(parent.reset_attempts)
        self.reset_reply = dict(parent.reset_reply)
        self.data = parent.data.resolve()/f'fork-private-{pid}'
        self.audio = []
        self.child_pid = pid
        self.origin = {'parent_pid': parent.client._proc.pid, 'parent_frame': parent.frames,
                       'template': int(template), 'handle': handle, 'child_pid': pid}
        try:
            # HELLO is served only after native private-data preparation.
            hello = _parse(self.engine.child(handle, 'HELLO'))
            if hello.get('role') != 'shadow' or int(hello['frames']) != parent.frames:
                raise RuntimeError(f'fork did not preserve the parent frame/role: {hello}')
            if Path(f'/proc/{pid}/cwd').resolve() != self.data:
                raise RuntimeError('fork does not own the declared private data cwd')
            self.audio.append(require_muted(self.data))
            self.client = _ForwardedClient(parent, self.engine, handle, pid, self.data)
            debug = self.client.debug()
            if debug.get('threads') != '1':
                raise RuntimeError(f'fork is not single threaded: {debug}')
            (self.run_dir/'fork_identity.json').write_text(json.dumps({**self.origin, 'data': str(self.data),
                         'hello': hello, 'debug': debug, 'audio': self.audio,
                         'scope': 'actual OS fork; no game-state serialization, resource write or reset'}, indent=2)+'\n')
        except BaseException:
            if self.client is not None:
                self.client.close()
            else:
                self.engine.child_quit(handle)
            raise

    def reset(self, *args, **kwargs):
        raise RuntimeError('fork teacher environments cannot reset or qualify as natural-start runs')
