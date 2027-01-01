package org.brain4j.core.layer.impl;

import java.util.random.RandomGenerator;

import org.brain4j.math.Tensors;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Tensor;

/** Mamba-1 learns a separate diagonal transition for every expanded channel. */
public final class Mamba1 extends MambaLayer {

    public Mamba1(int stateSize) {
        this(new Config(1, stateSize, 2, 1, 4, 1));
    }

    public Mamba1(Config config) {
        super(config, 1);
    }

    static void buildMixer(MambaLayer layer, int model, int inner) {
        int dtRank = Math.ceilDiv(model, 16);
        int n = layer.config.stateSize();
        checkSize(inner, dtRank + 2L * n);
        checkSize(layer.config.convWidth(), inner);
        layer.projections(model, inner, 2L * inner);
        layer.convolution(inner);
        layer.registerParam("x_proj", projectionWeights(inner, dtRank + 2 * n));
        layer.registerParam("dt_proj", Tensors.zeros(dtRank, inner));
        layer.registerParam("A_log", Tensors.zeros(inner, n));
    }

    static void initMixer(MambaLayer layer, RandomGenerator rng) {
        layer.initProjection("x_proj", rng);
        layer.initConvolution(rng);
        double bound = 1 / Math.sqrt(layer.param("dt_proj").shapeAt(0));
        layer.param("dt_proj").fill(() -> rng.nextDouble(-bound, bound));
        float[] a = layer.param("A_log").data();
        for (int i = 0; i < a.length; i++) {
            a[i] = (float) Math.log(1 + i % layer.config.stateSize());
        }
    }

    static Tensor mix(MambaLayer layer, Tensor projected, int inner, MambaState state) {
        Tensor x = layer.convolve(columns(projected, 0, inner), state);
        Tensor z = columns(projected, inner, inner);
        Tensor params = x.matmul(layer.param("x_proj"));
        int dtRank = layer.param("dt_proj").shapeAt(0);
        Tensor dt = layer.timeStep(columns(params, 0, dtRank).matmul(layer.param("dt_proj")));
        Tensor bc = columns(params, dtRank, 2 * layer.config.stateSize());
        return layer.scan(state, x, z, bc, dt, layer.decay(state), null);
    }
}
