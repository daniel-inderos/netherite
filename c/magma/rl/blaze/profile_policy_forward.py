"""Profile the learned shared decoder on fixed N=512 public-policy inputs."""

import argparse
import json
import os
import time

import numpy as np
import torch

from ppo_chain_cu import (ACTION_LOGIT_DIM, ChainPolicy, HEADS, NCH,
                          NSCAL, N_STAGES, load_policy_state,
                          policy_parameter_sha256)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def fixed_fixture(n, max_stage=None):
    generator = torch.Generator(device="cpu").manual_seed(775)
    planes = torch.rand((n, NCH, 36, 64), generator=generator)
    scalars = torch.rand((n, NSCAL), generator=generator) * 0.2
    stage_count = N_STAGES if max_stage is None else int(max_stage) + 1
    stages = torch.arange(n) % stage_count
    scalars[:, 0] = stages.float() / float(N_STAGES - 1)
    # Valid public required-tool, GUI, progress, yaw, pitch, and phase ranges.
    scalars[:, -9] = (stages % 3 == 0).float()
    scalars[:, -8:-6] = torch.rand((n, 2), generator=generator)
    scalars[:, -6:-4] = torch.rand((n, 2), generator=generator) * 2 - 1
    scalars[:, -4:-2] = torch.rand((n, 2), generator=generator) * 2 - 1
    scalars[:, -2] = torch.rand((n,), generator=generator) * 2 - 1
    scalars[:, -1] = (torch.arange(n) % 3).float() / 2.0
    uniforms = []
    for actions in HEADS:
        uniforms.append(torch.rand((n, actions), generator=generator)
                        .clamp_(1e-7, 1.0 - 1e-7))
    return planes, scalars, uniforms


def common_noise_actions(logits, uniforms):
    actions = []
    for head_logits, uniform in zip(logits, uniforms):
        noise = -torch.log(-torch.log(uniform.to(head_logits.device)))
        actions.append((head_logits + noise).argmax(1).cpu())
    return torch.stack(actions, dim=1)


def profile(net, planes, scalars, warmup, iterations, learned_only=False,
            active_public_options=None):
    device = planes.device
    with torch.no_grad():
        for _ in range(warmup):
            logits, value = (net.profile_learned_forward(planes, scalars)
                             if learned_only else net(
                                 planes, scalars,
                                 active_public_options=active_public_options))
        synchronize(device)
        begin = time.perf_counter()
        for _ in range(iterations):
            logits, value = (net.profile_learned_forward(planes, scalars)
                             if learned_only else net(
                                 planes, scalars,
                                 active_public_options=active_public_options))
        synchronize(device)
        elapsed = time.perf_counter() - begin
    return logits, value, elapsed / iterations


class TraceablePolicy(torch.nn.Module):
    """Tuple-return wrapper used only to measure TorchScript graph capture."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, planes, scalars):
        logits, value = self.policy(planes, scalars)
        return tuple(logits) + (value,)


def profile_trace(net, planes, scalars, warmup, iterations):
    wrapper = TraceablePolicy(net).eval()
    with torch.no_grad():
        traced = torch.jit.trace(
            wrapper, (planes, scalars), check_trace=False, strict=False)
        synchronize(planes.device)
        for _ in range(warmup):
            result = traced(planes, scalars)
        synchronize(planes.device)
        begin = time.perf_counter()
        for _ in range(iterations):
            result = traced(planes, scalars)
        synchronize(planes.device)
        elapsed = time.perf_counter() - begin
    return list(result[:-1]), result[-1], elapsed / iterations


def profile_compile(net, planes, scalars, warmup, iterations, backend):
    wrapper = TraceablePolicy(net).eval()
    compiled = torch.compile(wrapper, backend=backend, fullgraph=True)
    with torch.no_grad():
        for _ in range(warmup):
            result = compiled(planes, scalars)
        synchronize(planes.device)
        begin = time.perf_counter()
        for _ in range(iterations):
            result = compiled(planes, scalars)
        synchronize(planes.device)
        elapsed = time.perf_counter() - begin
    return list(result[:-1]), result[-1], elapsed / iterations


class StaticOutput(torch.nn.Module):
    def __init__(self, output):
        super().__init__()
        self.register_buffer("output", output)

    def forward(self, _value):
        return self.output


def decoder_only_cpu_policy(policy, planes, scalars):
    """Replace neural affine work so CPU public-decoder cost is isolated."""
    with torch.no_grad():
        conv = policy.conv(planes)
        legacy = scalars.clone()
        legacy[:, -1] = torch.round(scalars[:, -1] * 2.0) / 2.0
        features = torch.cat([conv, legacy], dim=1)
        hidden = policy.fc(features)
        packed = policy.policy_logits(hidden)
        value_features = policy.value_fc(features)
        value = policy.value(value_features)
    policy.conv = StaticOutput(torch.zeros_like(conv))
    policy.fc = StaticOutput(torch.zeros_like(hidden))
    policy.policy_logits = StaticOutput(torch.zeros_like(packed))
    policy.value_fc = StaticOutput(torch.zeros_like(value_features))
    policy.value = StaticOutput(torch.zeros_like(value))
    return policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--compile-backend")
    parser.add_argument("--op-profile", action="store_true")
    parser.add_argument("--learned-only", action="store_true")
    parser.add_argument("--decoder-only-cpu", action="store_true")
    parser.add_argument("--active-max-stage", type=int)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("explicit MPS benchmark requested but unavailable")

    planes_cpu, scalars_cpu, uniforms = fixed_fixture(
        args.n, args.active_max_stage)
    active_public_options = (None if args.active_max_stage is None else
                             tuple(range(args.active_max_stage + 1)))
    cpu = ChainPolicy().eval()
    load_policy_state(cpu, args.checkpoint, "cpu")
    serialized_hash = policy_parameter_sha256(cpu)
    mps = ChainPolicy().to("mps").eval()
    load_policy_state(mps, args.checkpoint, "mps")
    if serialized_hash != policy_parameter_sha256(mps):
        raise RuntimeError("CPU/MPS serialized policy hashes differ")

    decoder_cpu_seconds = None
    if args.decoder_only_cpu:
        decoder_cpu = ChainPolicy().eval()
        load_policy_state(decoder_cpu, args.checkpoint, "cpu")
        decoder_only_cpu_policy(
            decoder_cpu, planes_cpu, scalars_cpu)
        _, _, decoder_cpu_seconds = profile(
            decoder_cpu, planes_cpu, scalars_cpu,
            args.warmup, args.iterations,
            active_public_options=active_public_options)

    cpu_logits, cpu_value, cpu_seconds = profile(
        cpu, planes_cpu, scalars_cpu, args.warmup, args.iterations,
        args.learned_only, active_public_options)
    mps_logits, mps_value, mps_seconds = profile(
        mps, planes_cpu.to("mps"), scalars_cpu.to("mps"),
        args.warmup, args.iterations, args.learned_only,
        active_public_options)
    routed_reference_equal = None
    routed_reference_max_abs = None
    if active_public_options is not None:
        with torch.no_grad():
            reference_logits, reference_value = mps(
                planes_cpu.to("mps"), scalars_cpu.to("mps"))
        routed_reference_equal = all(torch.equal(a, b)
                                     for a, b in zip(
                                         mps_logits, reference_logits)) \
            and torch.equal(mps_value, reference_value)
        routed_reference_max_abs = max(
            [float((a - b).abs().max().cpu())
             for a, b in zip(mps_logits, reference_logits)]
            + [float((mps_value - reference_value).abs().max().cpu())])
    if args.op_profile:
        with torch.no_grad(), torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU],
                record_shapes=True) as op_profile:
            mps(planes_cpu.to("mps"), scalars_cpu.to("mps"))
            synchronize(torch.device("mps"))
        print(op_profile.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=40))
    traced_seconds = None
    traced_logits = None
    traced_value = None
    if args.trace:
        traced_logits, traced_value, traced_seconds = profile_trace(
            mps, planes_cpu.to("mps"), scalars_cpu.to("mps"),
            args.warmup, args.iterations)
    compiled_seconds = None
    compiled_logits = None
    compiled_value = None
    if args.compile_backend:
        compiled_logits, compiled_value, compiled_seconds = profile_compile(
            mps, planes_cpu.to("mps"), scalars_cpu.to("mps"),
            args.warmup, args.iterations, args.compile_backend)
    mps_logits_cpu = [value.cpu() for value in mps_logits]
    mps_value_cpu = mps_value.cpu()
    max_abs_by_head = [float((a - b).abs().max())
                       for a, b in zip(cpu_logits, mps_logits_cpu)]
    greedy_equal_by_head = [bool(torch.equal(a.argmax(1), b.argmax(1)))
                            for a, b in zip(cpu_logits, mps_logits_cpu)]
    cpu_actions = common_noise_actions(cpu_logits, uniforms)
    mps_actions = common_noise_actions(mps_logits, uniforms)
    min_probability_cpu = min(float(torch.softmax(value, 1).min())
                              for value in cpu_logits)
    min_probability_mps = min(float(torch.softmax(value, 1).min().cpu())
                              for value in mps_logits)
    result = {
        "fixture_seed": 775,
        "lanes": args.n,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "checkpoint": os.path.abspath(args.checkpoint),
        "policy_parameter_sha256": serialized_hash,
        "cpu_seconds_per_forward": cpu_seconds,
        "mps_seconds_per_forward": mps_seconds,
        "cpu_forwards_per_second": 1.0 / cpu_seconds,
        "mps_forwards_per_second": 1.0 / mps_seconds,
        "cpu_mps_max_abs_by_head": max_abs_by_head,
        "cpu_mps_value_max_abs": float(
            (cpu_value - mps_value_cpu).abs().max()),
        "cpu_mps_greedy_equal_by_head": greedy_equal_by_head,
        "cpu_mps_common_noise_sampled_rows_equal": bool(
            torch.equal(cpu_actions, mps_actions)),
        "cpu_mps_common_noise_different_rows": int(
            torch.any(cpu_actions != mps_actions, dim=1).sum()),
        "cpu_min_float32_action_probability": min_probability_cpu,
        "mps_min_float32_action_probability": min_probability_mps,
        "finite_cpu_logits": all(bool(torch.isfinite(value).all())
                                  for value in cpu_logits),
        "finite_mps_logits": all(bool(torch.isfinite(value).all())
                                  for value in mps_logits),
        "action_logit_dim": ACTION_LOGIT_DIM,
        "learned_only_diagnostic": args.learned_only,
        "active_max_stage": args.active_max_stage,
        "routed_reference_bit_exact": routed_reference_equal,
        "routed_reference_max_abs": routed_reference_max_abs,
    }
    if decoder_cpu_seconds is not None:
        result.update({
            "cpu_decoder_only_seconds_per_forward": decoder_cpu_seconds,
            "cpu_decoder_only_forwards_per_second": 1.0 / decoder_cpu_seconds,
        })
    if traced_seconds is not None:
        traced_logits_cpu = [value.cpu() for value in traced_logits]
        traced_actions = common_noise_actions(traced_logits, uniforms)
        result.update({
            "mps_traced_seconds_per_forward": traced_seconds,
            "mps_traced_forwards_per_second": 1.0 / traced_seconds,
            "mps_traced_eager_max_abs_by_head": [
                float((a - b).abs().max())
                for a, b in zip(mps_logits_cpu, traced_logits_cpu)],
            "mps_traced_eager_value_max_abs": float(
                (mps_value_cpu - traced_value.cpu()).abs().max()),
            "mps_traced_common_noise_sampled_rows_equal": bool(
                torch.equal(mps_actions, traced_actions)),
        })
    if compiled_seconds is not None:
        compiled_logits_cpu = [value.cpu() for value in compiled_logits]
        compiled_actions = common_noise_actions(compiled_logits, uniforms)
        result.update({
            "mps_compiled_backend": args.compile_backend,
            "mps_compiled_seconds_per_forward": compiled_seconds,
            "mps_compiled_forwards_per_second": 1.0 / compiled_seconds,
            "mps_compiled_eager_max_abs_by_head": [
                float((a - b).abs().max())
                for a, b in zip(mps_logits_cpu, compiled_logits_cpu)],
            "mps_compiled_eager_value_max_abs": float(
                (mps_value_cpu - compiled_value.cpu()).abs().max()),
            "mps_compiled_common_noise_sampled_rows_equal": bool(
                torch.equal(mps_actions, compiled_actions)),
        })
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args.output:
        tmp = args.output + ".tmp"
        with open(tmp, "w") as handle:
            handle.write(text)
        os.replace(tmp, args.output)


if __name__ == "__main__":
    main()
