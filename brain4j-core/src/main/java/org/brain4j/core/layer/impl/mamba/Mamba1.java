package org.brain4j.core.layer.impl.mamba;

import java.util.random.RandomGenerator;

import org.brain4j.math.Tensors;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Tensor;

/**
 * Mixes a sequence with a separate diagonal transition for each expanded channel.
 *
 * <p>Accepts one input of shape {@code [batch, time, model]} and returns the same
 * shape. Each head contains one expanded channel.
 */
public final class Mamba1 extends MambaLayer {

    private static final int TIME_STEP_RANK_DIVISOR = 16;

    /**
     * Creates a Mamba-1 mixer with expansion factor two and four convolution taps.
     *
     * @param stateSize positive state width per channel
     * @throws IllegalArgumentException if the state size is not positive
     */
    public Mamba1(int stateSize) {
        this(new Config(1, stateSize, 2, 1, 4, 1));
    }

    /**
     * Creates a Mamba-1 mixer with a custom configuration.
     *
     * @param config configuration for version {@code 1}
     * @throws IllegalArgumentException if the configuration is for a different version
     * @throws NullPointerException if the configuration is {@code null}
     */
    public Mamba1(Config config) {
        super(config, 1);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Mamba1 copyMixer() {
        return new Mamba1(config());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void buildMixer(int model, int inner, int heads) {
        int dtRank = Math.ceilDiv(model, TIME_STEP_RANK_DIVISOR);
        int stateSize = config().stateSize();

        checkSize(inner, dtRank + 2L * stateSize);
        checkSize(config().convWidth(), inner);

        registerProj(model, inner, 2L * inner);
        registerConv(inner);
        registerParam("x_proj", projectionWeights(inner, dtRank + 2 * stateSize));
        registerParam("dt_proj", Tensors.zeros(dtRank, inner));
        registerParam("A_log", Tensors.zeros(inner, stateSize));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void initMixer(RandomGenerator rng) {
        initProjection("x_proj", rng);
        initConvolution(rng);

        double bound = 1 / Math.sqrt(param("dt_proj").shapeAt(0));
        param("dt_proj").fill(() -> rng.nextDouble(-bound, bound));

        float[] logDecay = param("A_log").data();
        int stateSize = config().stateSize();

        for (int i = 0; i < logDecay.length; i++) {
            logDecay[i] = (float) Math.log(1 + i % stateSize);
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Tensor mix(Tensor projected, int inner, int heads, MambaState state) {
        Tensor input = convolve(columns(projected, 0, inner), state);
        Tensor gate = columns(projected, inner, inner);
        Tensor stateProjection = input.matmul(param("x_proj"));

        int dtRank = param("dt_proj").shapeAt(0);
        Tensor dt = timeStep(columns(stateProjection, 0, dtRank).matmul(param("dt_proj")));
        Tensor bc = columns(stateProjection, dtRank, 2 * config().stateSize());

        return scan(state, input, gate, bc, dt, decay(state), null);
    }
}
