from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import os

from tail_scope import qualify as q


class TestQualification(TestCase):
    def observation(self):
        return dict(version=q.VERSION, sources=q.source(), audit=q.AUDIT, inputs="1"*64,
                    screen="2"*64, plan=q.PLAN, passed=True, training=False)

    def test_decision(self):
        r=self.observation()
        self.assertEqual(q.verify(r),r)
        for change in (dict(plan="0"*64),dict(audit="0"*64),dict(training=1),dict(passed=1),
                       dict(passed=False),dict(inputs=None),dict(inputs="2"*64),
                       dict(extra=0),dict(sources="2"*64),dict(screen=None)):
            with self.assertRaises(ValueError):
                q.verify(dict(r,**change))

    def test_member_failure(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="",TOKENIZERS_PARALLELISM="false"), \
             patch.object(q,"Guard") as cls, patch("tail_filter.verify") as screen:
            screen.return_value=dict(version="tail-filter-v1",passed=False,commitment="2"*64)
            if "torch" in q.sys.modules:
                with self.assertRaises(ValueError):
                    q.qualify(Path("."))
                self.assertFalse(cls.called)
                return
            self.assertFalse(q.qualify(Path("."))["passed"])
            self.assertFalse(cls.return_value.bind.called)
            screen.return_value["commitment"]=None
            with self.assertRaises(ValueError):
                q.qualify(Path("."))
            self.assertFalse(cls.return_value.bind.called)
