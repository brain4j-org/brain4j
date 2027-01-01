package org.brain4j.core.layer.impl;

import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.operations.mamba.MambaRotary;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/** Mamba-3 rotates B and C and integrates successive inputs with an exponential trapezoidal rule. */
public final class Mamba3 extends MambaLayer {

    private static final double MIN_DECAY = 1e-4;

    /** Rank one selects SISO. Higher ranks share the state across input and output streams. */
    public Mamba3(int stateSize, int headDim, int mimoRank) {
        this(new Config(3, stateSize, 2, headDim, 0, mimoRank));
    }

    public Mamba3(Config config) {
        super(config, 3);
    }

    static void buildMixer(MambaLayer layer, int model, int inner, int heads) {
        int n = layer.config.stateSize(), rank = layer.config.mimoRank();
        checkSize(heads, 2L * rank * n);
        checkSize(rank, inner);
        layer.projections(model, inner, 2L * inner + 2L * rank * n + 3L * heads + n / 4);
        layer.registerParam("bc_norm", Tensors.ones(2, 1, n));
        layer.registerParam("bc_bias", Tensors.ones(2, rank, heads, n));
        if (rank > 1) {
            layer.registerParam("mimo_x", Tensors.zeros(rank, heads, layer.config.headDim()).fill(1f / rank));
            layer.registerParam("mimo_z", Tensors.ones(rank, heads, layer.config.headDim()));
            layer.registerParam("mimo_o", Tensors.zeros(rank, heads, layer.config.headDim()).fill(1f / rank));
        }
    }

    static Tensor mix(MambaLayer layer, Tensor projected, int inner, int heads, MambaState state) {
        int batch = projected.shapeAt(0), time = projected.shapeAt(1);
        int n = layer.config.stateSize(), rank = layer.config.mimoRank();
        Tensor z = columns(projected, 0, inner);
        Tensor x = columns(projected, inner, inner);
        Tensor bc = columns(projected, 2 * inner, 2 * rank * n);
        int offset = 2 * inner + 2 * rank * n;
        Tensor dt = layer.timeStep(columns(projected, offset, heads));
        Tensor a = columns(projected, offset + heads, heads);
        if (!(a instanceof GpuTensor)) {
            a = a.map(
                v -> v >= 0 ? -1 - v : -Math.max(MIN_DECAY, 1 / (1 - v)),
                v -> v >= 0 ? -1 : 1 / (1 - v) < MIN_DECAY ? 0 : -1 / ((1 - v) * (1 - v)));
        }
        Tensor lambda = columns(projected, offset + 2 * heads, heads).activate(Activations.SIGMOID.function());
        Tensor angles = columns(projected, offset + 3 * heads, n / 4);
        bc = norm(bc.reshape(batch * time, 2, rank, n), layer.param("bc_norm").broadcast(new int[] {2, rank, n}))
            .reshape(batch, time, 2, rank, 1, n)
            .broadcast(new int[] {batch, time, 2, rank, heads, n}).add(layer.param("bc_bias"));
        Tensor increments = angles.activate(Activations.TANH.function()).mul(Math.PI)
            .reshape(batch, time, 1, n / 4).broadcast(new int[] {batch, time, heads, n / 4})
            .mul(dt.reshape(batch, time, heads, 1));
        bc = new MambaRotary(state).apply(bc, increments);
        return layer.scan(state, x, z, bc, dt, a, lambda);
    }
}
