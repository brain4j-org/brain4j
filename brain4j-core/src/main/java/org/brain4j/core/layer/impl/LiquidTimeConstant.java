package org.brain4j.core.layer.impl;

import java.util.ArrayList;
import java.util.List;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.commons.Range;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Integrates a liquid time-constant recurrent state over time steps.
 * Use it for irregularly sampled sequences where adaptive dynamics help.
 *
 * <p>Accepts a signal tensor of shape {@code [batch, timesteps, features]} and
 * an optional time-delta tensor of shape {@code [batch, timesteps]}.
 */
public class LiquidTimeConstant extends Layer {

    /**
     * Configures the recurrent state and its integration over time.
     *
     * @param hiddenDimension number of features in each hidden state
     * @param solverSteps integration steps per time interval
     * @param tauMin lower bound on the time constant
     * @param returnSequences whether to return every hidden state or only the final one
     */
    public record Config(int hiddenDimension, int solverSteps, double tauMin, boolean returnSequences) {}

    protected final Config config;

    /**
     * Create a layer with default solver settings.
     */
    public LiquidTimeConstant(int hiddenDimension) {
        this(hiddenDimension, 6, 0.5, true);
    }

    /**
     * Create a layer with the given solver steps and output mode.
     */
    public LiquidTimeConstant(int hiddenDimension, int solverSteps, boolean returnSequences) {
        this(hiddenDimension, solverSteps, 0.5, returnSequences);
    }

    /**
     * Create a layer with the given solver steps, time floor and output mode.
     */
    public LiquidTimeConstant(int hiddenDimension, int solverSteps, double tauMin, boolean returnSequences) {
        this(new Config(hiddenDimension, solverSteps, tauMin, returnSequences));
    }

    /**
     * Create a layer with the given config.
     */
    public LiquidTimeConstant(Config config) {
        this.config = config;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void build(List<Shape> inputShapes) {
        int features = inputShapes.getFirst().last();
        int hidden = config.hiddenDimension;

        registerParam("weights_in", projectionWeights(features, hidden));
        registerParam("bias_in", Tensors.zeros(hidden));
        registerParam("weights_rec", projectionWeights(hidden, hidden));
        registerParam("bias_rec", Tensors.zeros(hidden));
        registerParam("weights_tau", projectionWeights(features, hidden));
        registerParam("bias_tau", Tensors.zeros(hidden));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        int features = inputShapes.getFirst().last();
        int hidden = config.hiddenDimension;

        generateWeights("weights_in", rng, features, hidden);
        generateWeights("weights_rec", rng, hidden, hidden);
        generateWeights("weights_tau", rng, features, hidden);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
        requireInputCount(inputShapes.size(), 1, 2);

        Shape signal = inputShapes.getFirst();
        requireRank("signal shape (without batch)", signal, 2, 2);

        if (inputShapes.size() == 2) {
            Shape deltas = inputShapes.get(1);
            requireRank("deltas shape (without batch)", deltas, 1, 1);

            if (deltas.dim(0) != signal.dim(0)) {
                throw new IllegalArgumentException("LiquidTimeConstant: deltas timesteps must match signal timesteps");
            }
        }

        int timesteps = signal.dim(0);

        if (config.returnSequences) {
            return List.of(Shape.of(timesteps, config.hiddenDimension));
        }

        return List.of(Shape.of(config.hiddenDimension));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 2);

        Tensor input = inputs[0];
        requireRank("signal", input.shape(), 3, 3);

        Tensor deltas = null;
        if (inputs.length == 2) {
            deltas = inputs[1];
            requireRank("deltas", deltas.shape(), 2, 2);
            if (deltas.shapeAt(0) != input.shapeAt(0) || deltas.shapeAt(1) != input.shapeAt(1)) {
                throw new IllegalArgumentException("LiquidTimeConstant: deltas must match signal batch and timesteps");
            }
        }

        int batch = input.shapeAt(0);
        int timesteps = input.shapeAt(1);
        int hidden = config.hiddenDimension;

        Tensor wIn = param("weights_in");
        Tensor bIn = param("bias_in");
        Tensor wRec = param("weights_rec");
        Tensor bRec = param("bias_rec");
        Tensor wTau = param("weights_tau");
        Tensor bTau = param("bias_tau");

        var tanh = Activations.TANH.function();
        var softplus = Activations.SOFTPLUS.function();

        Tensor h = Tensors.zeros(batch, hidden).withGrad();
        Tensor unitStep = Tensors.zeros(batch, hidden).fill((float) (1.0 / config.solverSteps));

        if (input instanceof GpuTensor gpu) {
            h = h.to(gpu.device()).withGrad();
            unitStep = unitStep.to(gpu.device());
        }

        List<Tensor> states = new ArrayList<>();

        for (int t = 0; t < timesteps; t++) {
            Tensor xt = input.slice(Range.all(), Range.point(t), Range.all()).squeeze(1);

            Tensor tau = xt.matmul(wTau).add(bTau).activate(softplus).add((float) config.tauMin);
            Tensor proj = xt.matmul(wIn).add(bIn);
            Tensor interval = deltas == null ? unitStep : unitStep.mul(deltas.slice(Range.all(), Range.point(t)));
            Tensor step = interval.div(tau);

            for (int s = 0; s < config.solverSteps; s++) {
                h = eulerStep(h, proj, step, wRec, bRec, tanh);
            }

            if (config.returnSequences) {
                states.add(h.reshape(batch, 1, hidden));
            }
        }

        if (config.returnSequences) {
            return new Tensor[] { Tensors.concat(states, 1) };
        }

        return new Tensor[] { h };
    }

    private Tensor eulerStep(Tensor h, Tensor proj, Tensor step, Tensor wRec, Tensor bRec, Activation tanh) {
        Tensor hProj = h.matmul(wRec).add(bRec);
        Tensor z = proj.add(hProj).activate(tanh);
        Tensor dh = z.sub(h);

        return h.add(step.mul(dh));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Layer copy() {
        LiquidTimeConstant copy = new LiquidTimeConstant(config);
        copyParameters(copy);

        return copy;
    }

    /**
     * Return the layer config.
     *
     * @return the config
     */
    public Config config() {
        return config;
    }
}
