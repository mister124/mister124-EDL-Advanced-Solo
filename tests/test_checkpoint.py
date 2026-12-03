import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from edl_advanced.checkpoint import read_recovery


class RecoveryIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='edl-checkpoint-test-')
        self.root=Path(self.temporary.name)
        self.slot=self.root/'b';self.slot.mkdir()
        files={}
        for name in ('policy.zip','replay_buffer.pkl','rng.pkl'):
            path=self.slot/name;path.write_bytes(name.encode())
            files[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        state=self.slot/'state.json'
        state.write_text(json.dumps({'files':files,'timesteps':64}),encoding='utf-8')
        self.pointer=self.root/'latest.json'
        self.pointer.write_text(json.dumps({'slot':'b','state_sha256':hashlib.sha256(state.read_bytes()).hexdigest()}),encoding='utf-8')

    def tearDown(self):
        resolved=self.root.resolve()
        self.assertEqual(resolved.parent,Path(tempfile.gettempdir()).resolve())
        self.assertTrue(resolved.name.startswith('edl-checkpoint-test-'))
        self.temporary.cleanup()

    def test_partial_inactive_slot_does_not_destroy_active_snapshot(self):
        inactive=self.root/'a';inactive.mkdir()
        (inactive/'state.json').write_text('{partial',encoding='utf-8')
        directory,state=read_recovery(self.pointer)
        self.assertEqual(directory,self.slot.resolve())
        self.assertEqual(state['timesteps'],64)

    def test_state_tamper_is_rejected(self):
        (self.slot/'state.json').write_text('{}',encoding='utf-8')
        with self.assertRaises(ValueError):read_recovery(self.pointer)

    def test_replay_tamper_is_rejected(self):
        (self.slot/'replay_buffer.pkl').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):read_recovery(self.pointer)


if __name__=='__main__':unittest.main()
