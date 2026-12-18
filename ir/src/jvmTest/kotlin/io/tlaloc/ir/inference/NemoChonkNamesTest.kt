package io.tlaloc.ir.inference

import io.tlaloc.core.io.JsonObject
import io.tlaloc.core.io.parseJson
import org.junit.jupiter.api.Assumptions.assumeTrue
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

/**
 * [NemoChonkNames] parses the Megatron trunk tensor names. Representative names cover
 * every component kind; when the real tensor index is present, every trunk tensor must
 * parse (no unmapped weight), proving the map is complete for the text model.
 */
class NemoChonkNamesTest {
    @Test
    fun parsesRepresentativeNames() {
        fun t(name: String) = NemoChonkNames.parse(name)
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.WQ), t("layers.7.attention.wq.weight"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.WQ), t("layers.7.attention.wq.qscale_weight"))
        assertEquals(NemoChonkNames.Tensor(0, NemoChonkNames.Kind.Q_CONV1D), t("layers.0.attention.q_conv1d.weight"))
        assertEquals(NemoChonkNames.Tensor(0, NemoChonkNames.Kind.DECAY_A_LOG), t("layers.0.attention.decay.A_log"))
        assertEquals(NemoChonkNames.Tensor(5, NemoChonkNames.Kind.INDEXER_WQ_B), t("layers.5.attention.indexer.wq_b.weight"))
        assertEquals(NemoChonkNames.Tensor(5, NemoChonkNames.Kind.INDEXER_K_NORM), t("layers.5.attention.indexer.k_norm.bias"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.EXPERT_W1, expert = 3), t("layers.7.experts.3.w1.weight"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.EXPERT_W2, expert = 3), t("layers.7.experts.3.w2.weight_scale"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.ROUTED_EXPERT_DOWN), t("layers.7.routed_expert_down_proj.weight"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.ROUTER_BIASES), t("layers.7.router_biases"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.SHARED_W1), t("layers.7.shared_experts.w1.weight"))
        assertEquals(NemoChonkNames.Tensor(7, NemoChonkNames.Kind.ATTN_CONN_RETENTION), t("layers.7.attention_connection.writer.discount.retention_logit"))
        assertEquals(NemoChonkNames.Tensor(1, NemoChonkNames.Kind.FFN_W1), t("layers.1.ffn.ffn.w1.weight"))
        assertEquals(NemoChonkNames.Tensor(0, NemoChonkNames.Kind.WQ, mtp = true), t("mtp_layers.0.attention.wq.weight"))
        // Globals and vision are not trunk tensors.
        assertNull(t("tok_embeddings.weight"))
        assertNull(t("output.weight"))
        assertNull(t("vision_encoder.transformer.layers.0.attention.wq.weight"))
        assertEquals("tok_embeddings.weight", NemoChonkNames.EMBED_TOKENS)
        assertEquals("output.weight", NemoChonkNames.LM_HEAD)
    }

    private fun locateIndex(): Path? {
        val rel = "harness/python/nemochonk/consolidated.safetensors.index.json"
        var dir: Path? = Path.of(System.getProperty("user.dir")).toAbsolutePath()
        while (dir != null) {
            val hit = dir.resolve(rel)
            if (Files.isRegularFile(hit)) return hit
            dir = dir.parent
        }
        return null
    }

    @Test
    fun everyTrunkTensorInTheIndexParses() {
        val path = locateIndex()
        assumeTrue(path != null, "tensor index not present (fetch into harness/python/nemochonk/)")
        val root = parseJson(path!!.toFile().readText()) as JsonObject
        val wm = root.obj("weight_map")
        var trunk = 0
        var unmapped = 0
        for (name in wm.fields.keys) {
            if (!name.startsWith("layers.") && !name.startsWith("mtp_layers.")) continue
            trunk++
            if (NemoChonkNames.parse(name) == null) {
                unmapped++
                if (unmapped <= 10) println("UNMAPPED: $name")
            }
        }
        assertTrue(trunk > 60000, "expected ~60k trunk tensors, got $trunk")
        assertEquals(0, unmapped, "$unmapped trunk tensors unmapped")
    }
}