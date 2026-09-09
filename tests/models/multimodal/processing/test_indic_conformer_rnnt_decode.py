# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Greedy RNN-T decoding: eager reference, and the CUDA-graph path against it.

The eager `RNNTGreedyDecoder.decode` is the reference implementation, so the
CUDA-graph decoder's contract is not "close enough" but *bit-identical token
ids* — a near-tie in the transducer argmax changes the transcript, and this
model's stacked per-language heads make near-ties easy to hit.
"""

import pytest
import torch

from vllm.model_executor.models.indic_conformer_rnnt import RNNTGreedyDecoder

BLOCK_SIZE = 256
NUM_LANGUAGES = 22
MAX_SYMBOLS = 10
ENCODER_HIDDEN = 64

requires_graph = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA graph decoding requires a GPU",
)


def build_decoder(
    seed: int, *, blank_bias: float = 0.0, max_symbols: int = MAX_SYMBOLS
):
    """A small but structurally faithful decoder with reproducible weights."""
    torch.manual_seed(seed)
    decoder = RNNTGreedyDecoder(
        encoder_hidden=ENCODER_HIDDEN,
        pred_hidden=32,
        joint_hidden=32,
        num_layers=2,
        block_size=BLOCK_SIZE,
        num_languages=NUM_LANGUAGES,
        max_symbols=max_symbols,
    )
    torch.nn.init.normal_(decoder.joint.head_weight, std=0.2)
    torch.nn.init.normal_(decoder.joint.head_bias, std=0.2)
    if blank_bias:
        # Steer the argmax toward or away from the local blank to reach the
        # blank-heavy and symbol-cap regimes on purpose rather than by luck.
        decoder.joint.head_bias.data[:, BLOCK_SIZE] += blank_bias
    return decoder.eval().float()


def encoder_output(batch: int, frames: int, seed: int, device):
    torch.manual_seed(seed + 1000)
    return torch.randn(batch, frames, ENCODER_HIDDEN, device=device)


def precapture(decoder, shapes, *, budget=None):
    """Pre-capture `shapes`, the way the server does at warmup.

    Graphs are only ever captured here. Capturing from `decode()` is what
    crashed the engine, so the tests must not be able to do it either.
    """
    decoder.use_cuda_graph = True
    decoder._graph_manager = None
    decoder._graph_decoder = None
    return decoder.precapture_graphs(shapes, torch.device("cuda"), budget)


def decode_both(decoder, encoded, lengths, languages, *, shapes=None):
    """Run the eager path and the pre-captured graph path over one input."""
    decoder.use_cuda_graph = False
    eager = decoder.decode(encoded, lengths, languages)

    batch, frames, _ = encoded.shape
    if decoder._graph_decoder is None:
        precapture(decoder, shapes or [(batch, frames)])
    decoder.use_cuda_graph = True
    assert decoder._graph_manager.get(batch, frames, encoded.device) is not None, (
        f"batch={batch} frames={frames} was not pre-captured, so this would "
        "silently compare the eager path against itself"
    )
    graph = decoder.decode(encoded, lengths, languages)
    return eager, graph


def assert_identical(eager, graph):
    assert len(eager) == len(graph)
    for lane, (want, got) in enumerate(zip(eager, graph)):
        assert torch.equal(
            want, got
        ), f"lane {lane} diverged\n  eager={want.tolist()}\n  graph={got.tolist()}"


class TestEagerDecoder:
    """Behaviour of the reference decoder itself, which had no coverage."""

    def test_blank_only_emits_nothing(self):
        decoder = build_decoder(1, blank_bias=20.0)
        encoded = encoder_output(4, 12, 1, "cpu")
        lengths = torch.tensor([12] * 4)
        hypotheses = decoder.decode(encoded, lengths, torch.tensor([3] * 4))
        assert [len(h) for h in hypotheses] == [0, 0, 0, 0]

    def test_zero_length_lane_yields_empty_hypothesis(self):
        decoder = build_decoder(2, blank_bias=-20.0)
        encoded = encoder_output(3, 8, 2, "cpu")
        hypotheses = decoder.decode(
            encoded, torch.tensor([8, 0, 4]), torch.tensor([1, 1, 1])
        )
        assert len(hypotheses[1]) == 0
        assert len(hypotheses[2]) == len(hypotheses[0]) // 2

    def test_max_symbols_caps_emissions_per_frame(self):
        # With blanks suppressed every frame emits exactly `max_symbols`.
        for cap in (1, 3):
            decoder = build_decoder(3, blank_bias=-20.0, max_symbols=cap)
            encoded = encoder_output(2, 9, 3, "cpu")
            hypotheses = decoder.decode(
                encoded, torch.tensor([9, 9]), torch.tensor([0, 0])
            )
            assert [len(h) for h in hypotheses] == [9 * cap, 9 * cap]

    def test_ids_land_in_the_lane_language_block(self):
        decoder = build_decoder(4, blank_bias=-20.0)
        encoded = encoder_output(2, 6, 4, "cpu")
        languages = torch.tensor([0, 7])
        hypotheses = decoder.decode(encoded, torch.tensor([6, 6]), languages)
        for lane, language in enumerate(languages.tolist()):
            start = language * BLOCK_SIZE
            assert (
                (hypotheses[lane] >= start) & (hypotheses[lane] < start + BLOCK_SIZE)
            ).all()

    def test_prediction_network_is_fed_local_ids(self):
        """Global ids into the prediction net produce fluent-but-wrong text.

        Feeding local ids is what the eager loop does; assert it by checking
        the embedding is only ever indexed inside the local range plus blank.
        """
        decoder = build_decoder(5, blank_bias=-20.0)
        seen = []
        original = decoder.prediction.embedding.forward
        decoder.prediction.embedding.forward = lambda t: seen.append(
            t.clone()
        ) or original(t)
        decoder.decode(
            encoder_output(2, 5, 5, "cpu"), torch.tensor([5, 5]), torch.tensor([9, 21])
        )
        # Step 0 is the global blank (`blank_as_pad`); every later step is local.
        assert torch.equal(seen[0], torch.tensor([decoder.global_blank_id] * 2))
        for tokens in seen[1:]:
            assert int(tokens.max()) <= BLOCK_SIZE


@requires_graph
class TestCudaGraphMatchesEager:
    @pytest.mark.parametrize("batch", [1, 4, 8, 16, 32])
    def test_batch_sizes(self, batch):
        decoder = build_decoder(batch).cuda()
        encoded = encoder_output(batch, 24, batch, "cuda")
        assert_identical(
            *decode_both(
                decoder,
                encoded,
                torch.tensor([24] * batch, device="cuda"),
                torch.tensor([3] * batch, device="cuda"),
            )
        )

    def test_ragged_lengths_in_one_batch(self):
        decoder = build_decoder(7).cuda()
        lengths = torch.tensor([40, 1, 17, 33, 5, 40], device="cuda")
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(6, 40, 7, "cuda"),
                lengths,
                torch.tensor([3] * 6, device="cuda"),
            )
        )

    def test_mixed_languages_in_one_batch(self):
        decoder = build_decoder(11).cuda()
        languages = torch.tensor([0, 1, 5, 9, 13, 21, 3, 17], device="cuda")
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(8, 20, 11, "cuda"),
                torch.tensor([20] * 8, device="cuda"),
                languages,
            )
        )

    @pytest.mark.parametrize(
        "name,blank_bias", [("blank_heavy", 8.0), ("emission_heavy", -8.0)]
    )
    def test_blank_and_emission_regimes(self, name, blank_bias):
        decoder = build_decoder(5, blank_bias=blank_bias).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(8, 30, 5, "cuda"),
                torch.tensor([30] * 8, device="cuda"),
                torch.tensor([4] * 8, device="cuda"),
            )
        )

    @pytest.mark.parametrize("cap", [1, 2, 10])
    def test_max_symbols_termination(self, cap):
        """Also covers the saturated case, where every slot is claimed."""
        decoder = build_decoder(5, blank_bias=-8.0, max_symbols=cap).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(8, 20, 5, "cuda"),
                torch.tensor([20] * 8, device="cuda"),
                torch.tensor([4] * 8, device="cuda"),
            )
        )

    def test_lanes_finishing_at_different_times(self):
        decoder = build_decoder(9).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(4, 16, 9, "cuda"),
                torch.tensor([16, 0, 8, 0], device="cuda"),
                torch.tensor([2] * 4, device="cuda"),
            )
        )

    def test_every_lane_empty(self):
        decoder = build_decoder(9).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(4, 16, 9, "cuda"),
                torch.zeros(4, dtype=torch.long, device="cuda"),
                torch.tensor([2] * 4, device="cuda"),
            )
        )

    def test_single_frame(self):
        decoder = build_decoder(13).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(3, 1, 13, "cuda"),
                torch.ones(3, dtype=torch.long, device="cuda"),
                torch.tensor([6, 7, 8], device="cuda"),
            )
        )

    def test_graph_is_reused_across_shapes(self):
        """One sealed manager, many shapes: stale buffers would show up here."""
        decoder = build_decoder(21).cuda()
        shapes = [(4, 12), (4, 60), (8, 20)]
        for batch, frames, lengths in (
            (4, 12, [12, 6, 12, 3]),
            (4, 60, [60, 31, 2, 60]),  # a wider bucket than the first decode
            (4, 12, [11, 12, 1, 7]),  # back onto the larger graph
            (8, 20, [20] * 8),  # a different batch size
        ):
            assert_identical(
                *decode_both(
                    decoder,
                    encoder_output(batch, frames, frames, "cuda"),
                    torch.tensor(lengths, device="cuda"),
                    torch.tensor([3] * batch, device="cuda"),
                    shapes=shapes,
                )
            )

    def test_repeated_replay_is_stable(self):
        decoder = build_decoder(23).cuda()
        encoded = encoder_output(4, 18, 23, "cuda")
        lengths = torch.tensor([18, 9, 18, 4], device="cuda")
        languages = torch.tensor([3] * 4, device="cuda")
        eager, first = decode_both(decoder, encoded, lengths, languages)
        assert_identical(eager, first)
        for _ in range(3):
            assert_identical(eager, decoder.decode(encoded, lengths, languages))


@requires_graph
class TestPrecaptureLifecycle:
    """The graph path may only capture at warmup, and never during decoding."""

    @pytest.mark.parametrize("bucket", [128, 512])
    @pytest.mark.parametrize("cap", [1, 10])
    def test_wide_bucket_is_bit_exact_for_a_short_utterance(self, bucket, cap):
        """Pre-capture makes the bucket much wider than the audio it decodes.

        Both bounds the body clamps against — the gather's and the slot's — come
        from the true frame count rather than the bucket width, so widening the
        bucket must not move a single token.
        """
        decoder = build_decoder(41, blank_bias=-8.0, max_symbols=cap).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(4, 40, 41, "cuda"),
                torch.tensor([40, 40, 23, 40], device="cuda"),
                torch.tensor([4] * 4, device="cuda"),
                shapes=[(4, bucket)],
            )
        )

    def test_replaying_past_completion_does_not_corrupt_output(self):
        """The host loop over-replays by up to `sync_interval - 1` steps.

        The done-flag is only read every `sync_interval` replays, so every
        decode runs some number of steps after the last lane finished. Those
        steps must be inert. Force the extreme case — a poll interval far wider
        than the whole decode, so the loop runs all `max_steps` replays without
        ever breaking early — and require the ids to still match eager.
        """
        decoder = build_decoder(56, blank_bias=4.0).cuda()
        encoded = encoder_output(4, 32, 56, "cuda")
        lengths = torch.tensor([32, 9, 20, 3], device="cuda")
        languages = torch.tensor([2, 5, 2, 9], device="cuda")

        decoder.sync_interval = 10_000
        eager, graph = decode_both(decoder, encoded, lengths, languages)
        assert_identical(eager, graph)

    def test_survives_empty_cache_between_replays(self):
        """The regression itself: capture, release every cached block, replay.

        This is what killed the engine on its first request. `empty_cache()` is
        the sharpest form of the segment release that a memory-constrained
        engine performs as ordinary steady-state behaviour.
        """
        decoder = build_decoder(54, blank_bias=-4.0).cuda()
        encoded = encoder_output(4, 96, 54, "cuda")
        lengths = torch.tensor([96, 71, 96, 40], device="cuda")
        languages = torch.tensor([2, 5, 2, 9], device="cuda")

        decoder.use_cuda_graph = False
        eager = decoder.decode(encoded, lengths, languages)

        precapture(decoder, [(4, 96)])
        decoder.use_cuda_graph = True
        assert decoder._graph_manager.get(4, 96, encoded.device) is not None

        for _ in range(3):
            torch.cuda.empty_cache()
            assert_identical(eager, decoder.decode(encoded, lengths, languages))

    def test_gather_clamp_bound_tracks_the_true_frame_count(self):
        """The graph clamps the gather exactly where eager does.

        A finished lane keeps gathering `frame.clamp(max=bound)` every step. The
        bound is unobservable today, because a lane can only saturate its buffer
        by emitting on every frame — which makes it the longest lane, so it
        finishes last and nothing overwrites a committed slot. It stops being
        unobservable the moment the saturated-buffer overwrite is fixed or a
        lane's capacity stops being tied to the batch's frame width, and a
        pre-captured bucket is several times wider than the audio. So pin it.
        """
        decoder = build_decoder(55).cuda()
        precapture(decoder, [(2, 512)])
        encoded = encoder_output(2, 37, 55, "cuda")
        decoder.decode(
            encoded,
            torch.tensor([37, 12], device="cuda"),
            torch.tensor([3, 3], device="cuda"),
        )
        state = decoder._graph_manager.get(2, 37, encoded.device)
        assert state.frames == 512
        assert int(state.frame_limit) == 36

    @pytest.mark.parametrize("batch", [1, 2, 3, 4, 5, 8, 16, 32])
    def test_precaptured_batch_sizes(self, batch):
        """Every size is reachable: a batch is a scheduler group, not a power of two."""
        decoder = build_decoder(batch + 100).cuda()
        assert_identical(
            *decode_both(
                decoder,
                encoder_output(batch, 30, batch, "cuda"),
                torch.tensor([30] * batch, device="cuda"),
                torch.tensor([7] * batch, device="cuda"),
                shapes=[(batch, 384)],
            )
        )

    def test_uncaptured_shape_falls_back_without_capturing(self):
        decoder = build_decoder(43).cuda()
        precapture(decoder, [(4, 128)])
        before = decoder._graph_manager.num_graphs

        encoded = encoder_output(5, 20, 43, "cuda")
        lengths = torch.tensor([20] * 5, device="cuda")
        languages = torch.tensor([2] * 5, device="cuda")
        assert decoder._graph_manager.get(5, 20, encoded.device) is None

        got = decoder.decode(encoded, lengths, languages)
        decoder.use_cuda_graph = False
        assert_identical(decoder.decode(encoded, lengths, languages), got)
        assert decoder._graph_manager.num_graphs == before

    def test_frames_beyond_the_bucket_fall_back(self):
        decoder = build_decoder(45).cuda()
        precapture(decoder, [(2, 128)])
        assert decoder._graph_manager.get(2, 200, torch.device("cuda")) is None

    def test_capture_after_seal_raises(self):
        from vllm.model_executor.models.indic_conformer_rnnt_graph import (
            RNNTGraphCaptureError,
        )

        decoder = build_decoder(47).cuda()
        precapture(decoder, [(2, 128)])
        manager = decoder._graph_manager
        assert manager.sealed
        with pytest.raises(RNNTGraphCaptureError, match="after warmup"):
            manager.precapture([(3, 128)], torch.device("cuda"))

    def test_shape_switching_replays_repeatedly(self):
        """Interleave shapes the way a server does, and look for drift."""
        decoder = build_decoder(49).cuda()
        shapes = [(1, 128), (3, 128), (8, 128)]
        precapture(decoder, shapes)

        cases = []
        for batch, _ in shapes:
            encoded = encoder_output(batch, 45, batch, "cuda")
            lengths = torch.tensor([45] * batch, device="cuda")
            languages = torch.tensor([11] * batch, device="cuda")
            decoder.use_cuda_graph = False
            cases.append(
                (
                    encoded,
                    lengths,
                    languages,
                    decoder.decode(encoded, lengths, languages),
                )
            )

        decoder.use_cuda_graph = True
        for _ in range(20):
            for encoded, lengths, languages, want in cases:
                assert_identical(want, decoder.decode(encoded, lengths, languages))

    def test_missed_shape_logs_once(self, caplog):
        decoder = build_decoder(51).cuda()
        precapture(decoder, [(2, 128)])
        encoded = encoder_output(6, 12, 51, "cuda")
        lengths = torch.tensor([12] * 6, device="cuda")
        languages = torch.tensor([1] * 6, device="cuda")

        with caplog.at_level("INFO"):
            decoder.decode(encoded, lengths, languages)
            decoder.decode(encoded, lengths, languages)
        assert sum("no pre-captured graph" in r.message for r in caplog.records) == 1

    def test_memory_budget_skips_shapes_rather_than_failing(self):
        decoder = build_decoder(53).cuda()
        # Enough for the smallest shape only; the rest must decode eagerly.
        captured = precapture(decoder, [(1, 128), (32, 512)], budget=2**20)
        assert captured == 1
        assert decoder._graph_manager.get(32, 512, torch.device("cuda")) is None


@requires_graph
def test_falls_back_to_eager_on_cpu_input():
    """The flag must never make a CPU decode fail; it just does nothing."""
    decoder = build_decoder(31)
    decoder.use_cuda_graph = True
    hypotheses = decoder.decode(
        encoder_output(2, 6, 31, "cpu"), torch.tensor([6, 6]), torch.tensor([1, 1])
    )
    assert len(hypotheses) == 2
