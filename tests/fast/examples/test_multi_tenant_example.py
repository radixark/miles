from examples.multi_lora.run_multi_tenant_example import MARKERS, PROMPT, build_datums


class _ByteTokenizer:
    def encode(self, text, *, add_special_tokens=True):
        return ([256] if add_special_tokens else []) + list(text.encode())


def test_only_the_marker_completion_contributes_to_each_tenants_loss():
    tokenizer = _ByteTokenizer()
    prompt = tokenizer.encode(PROMPT)
    for marker in MARKERS:
        completion = tokenizer.encode(f" {marker}.", add_special_tokens=False)
        datums = build_datums(tokenizer, marker)
        assert len(datums) == 4
        assert datums[0].model_input.to_ints() == prompt + completion[:-1]
        for datum in datums:
            inputs = datum.model_input.to_ints()
            targets = datum.loss_fn_inputs["target_tokens"].data
            weights = datum.loss_fn_inputs["weights"].data
            assert inputs[1:] == targets[:-1]
            assert targets[-len(completion) :] == completion
            assert weights == [0.0] * (len(inputs) - len(completion)) + [1.0] * len(completion)
