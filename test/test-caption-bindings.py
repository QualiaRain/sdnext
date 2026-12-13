"""Offline regression test for caption and analyze UI argument binding."""

import ast
import inspect
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


root = Path(__file__).resolve().parent.parent


def load_function(filename, name, namespace):
    tree = ast.parse((root / filename).read_text(encoding='utf8'))
    function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[function], type_ignores=[]), filename, 'exec'), namespace) # pylint: disable=exec-used
    return namespace[name]


class CaptionBindingTests(unittest.TestCase):
    def test_caption_and_analyze_bind_optional_arguments_by_name(self):
        vqa = SimpleNamespace(caption=Mock(return_value='caption'), analyze=Mock(return_value='analysis'), get_last_annotated_image=lambda: None)
        caption = ModuleType('modules.caption')
        caption.vqa = vqa
        namespace = {'log': Mock(), 'gr': SimpleNamespace(update=lambda **kwargs: kwargs)}
        function = load_function('modules/ui_caption.py', 'caption_wrapper', namespace)
        fields = list(inspect.signature(function).parameters)
        values = dict.fromkeys(fields, None)
        values.update(tab=0, vlm_prefill='prefill', vlm_thinking_mode=True, vlm_custom_args='custom')
        packages = {'modules': ModuleType('modules'), 'modules.caption': caption}
        with patch.dict(sys.modules, packages):
            self.assertEqual(function(**values)[0], 'caption')
            self.assertEqual(len(vqa.caption.call_args.args), 5)
            self.assertEqual(vqa.caption.call_args.kwargs, {'prefill': 'prefill', 'thinking_mode': True, 'custom_args': 'custom'})
            values['tab'] = 1
            self.assertEqual(function(**values)[0], 'analysis')
            self.assertEqual(len(vqa.analyze.call_args.args), 5)
            self.assertEqual(vqa.analyze.call_args.kwargs, {'thinking_mode': True, 'custom_args': 'custom'})


    def test_openclip_buttons_pass_one_input_per_parameter(self):
        functions = {node.name: node for node in ast.parse((root / 'modules/caption/openclip.py').read_text(encoding='utf8')).body if isinstance(node, ast.FunctionDef)}
        bindings = []
        for node in ast.walk(ast.parse((root / 'modules/ui_caption.py').read_text(encoding='utf8'))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'click'):
                continue
            kwargs = {keyword.arg: keyword.value for keyword in node.keywords}
            fn = kwargs.get('fn')
            if '_js' in kwargs or not (isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == 'openclip'):
                continue # a _js handler can rewrite the inputs, as getCaptionActiveTab does for the dummy input
            parameters = functions[fn.attr].args
            positional = len(parameters.posonlyargs) + len(parameters.args)
            inputs = len(kwargs['inputs'].elts)
            bindings.append(fn.attr)
            self.assertTrue(positional - len(parameters.defaults) <= inputs <= positional, f'{fn.attr}: inputs={inputs} parameters={positional}') # gradio calls fn(*inputs)
        self.assertIn('caption_batch', bindings)


if __name__ == '__main__':
    unittest.main()
