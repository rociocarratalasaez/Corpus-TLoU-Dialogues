"""Regression tests for incomplete Harmony output and false-positive smoke tests."""
import unittest
from unittest.mock import patch

import gpt_oss_runtime as runtime
from prediction_scoring import parse_prediction, TASK_LABELS, INVALID_PREDICTION


class FinalAnswerTests(unittest.TestCase):
    def test_analysis_is_not_a_prediction(self):
        raw = '<|channel|>analysis<|message|>The label might be Positive.<|end|>'
        final, status = runtime.extract_final(raw)
        self.assertEqual(status, 'missing_final')
        self.assertEqual(parse_prediction(final, TASK_LABELS['polarity']).label, INVALID_PREDICTION)

    def test_complete_final_after_analysis(self):
        raw = ('<|channel|>analysis<|message|>Negative?<|end|>'
               '<|start|>assistant<|channel|>final<|message|>Positive<|return|>')
        self.assertEqual(runtime.extract_final(raw), ('Positive', 'complete'))

    def test_new_token_spellings(self):
        raw = '<|meta_sep|>analysis<|im_sep|>x<|im_end|><|im_start|>assistant<|meta_sep|>final<|im_sep|>Neutral<|fim_suffix|>'
        self.assertEqual(runtime.extract_final(raw), ('Neutral', 'complete'))

    def test_truncated_final_is_invalid_even_if_label_looks_complete(self):
        self.assertEqual(runtime.extract_final('<|channel|>final<|message|>Positive'), ('', 'incomplete_final'))

    def test_tool_handoff_is_invalid(self):
        self.assertEqual(runtime.extract_final('<|channel|>final<|message|>Positive<|ghissue|>'), ('', 'incomplete_final'))

    def test_control_tokens_and_multiple_finals_rejected(self):
        for raw in ('<|channel|>final<|message|>Positive<|end|><|return|>',
                    '<|channel|>final<|message|>Positive<|return|><|channel|>final<|message|>Negative<|return|>'):
            self.assertEqual(runtime.extract_final(raw)[0], '')

    def test_explanatory_final_uses_unchanged_strict_parser(self):
        final, status = runtime.extract_final('<|channel|>final<|message|>The polarity is Positive.<|return|>')
        self.assertEqual(status, 'complete')
        self.assertEqual(parse_prediction(final, TASK_LABELS['polarity']).label, INVALID_PREDICTION)

    def test_smoke_does_not_accept_no_exception_as_success(self):
        for output in ({'final_status': 'missing_final', 'final': ''},
                       {'final_status': 'complete', 'final': 'Not OK'}):
            with patch.object(runtime, 'generate', return_value=output):
                with self.assertRaises(RuntimeError):
                    runtime.smoke_check(None, None)

    def test_smoke_requires_exact_completed_ok(self):
        output = {'final_status': 'complete', 'final': 'OK'}
        with patch.object(runtime, 'generate', return_value=output):
            self.assertEqual(runtime.smoke_check(None, None), output)


if __name__ == '__main__':
    unittest.main()
