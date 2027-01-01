package org.brain4j.core.layer.impl.mamba;

import java.util.List;
import java.util.Objects;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.operations.mamba.MambaDepthwise;
import org.brain4j.math.operations.mamba.MambaScan;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;
import org.brain4j.math.weightsinit.impl.UniformFanInInit;

import static org.brain4j.math.commons.Range.all;
import static org.brain4j.math.commons.Range.interval;

/**
 * Mixes a sequence with a causal state-space recurrence.
 *
 * <p>Accepts one input of shape {@code [batch, time, model]} with positive batch
 * and time sizes, and returns a tensor of the same shape. Use {@code [time, model]}
 * in a model layout, with {@code -1} for variable time. The expanded model width
 * must be divisible by the configured head dimension. Input and weights must
 * share a device. GPU execution uses CUDA.
 *
 * <p>For incremental prediction, reuse a decoding cache and call
 * {@link StatesCache#advance(int)} once per chunk after all layers have run.
 * Apply any residual connection or pre-normalization in the surrounding block.
 */
public abstract sealed class MambaLayer extends Layer permits Mamba1, Mamba2, Mamba3 {

    private static final double MIN_INITIAL_TIME_STEP = 0.001;
    private static final double MAX_INITIAL_TIME_STEP = 0.1;
    private static final double RMS_NORM_EPSILON = 1e-5;

    private final Config config;

    /**
     * Configures the projection dimensions and recurrence variant.
     *
     * @param version mixer variant, from {@code 1} through {@code 3}
     * @param stateSize positive state width per channel, even and at least four for Mamba-3
     * @param expand positive factor applied to the model width
     * @param headDim positive number of channels per head, fixed to one for Mamba-1
     * @param convWidth positive number of causal convolution taps for Mamba-1 and Mamba-2, zero for Mamba-3
     * @param mimoRank positive number of streams per head, fixed to one for Mamba-1 and Mamba-2
     */
    public record Config(int version, int stateSize, int expand, int headDim, int convWidth, int mimoRank) {
        public Config {
            if (version < 1 || version > 3 || stateSize < 1 || expand < 1 || headDim < 1 || mimoRank < 1) {
                throw new IllegalArgumentException("Expected Mamba version 1, 2 or 3 and positive dimensions");
            }
            if (version == 1 && headDim != 1) {
                throw new IllegalArgumentException("Mamba-1 has one channel per head");
            }
            if (version < 3 && (convWidth < 1 || mimoRank != 1)) {
                throw new IllegalArgumentException("Mamba-1 and Mamba-2 require a causal convolution and rank one");
            }
            if (version == 3 && (convWidth != 0 || stateSize < 4 || stateSize % 2 != 0)) {
                throw new IllegalArgumentException(
                        "Mamba-3 requires no convolution and an even state size of at least 4");
            }
        }
    }

    MambaLayer(Config config, int version) {
        this.config = Objects.requireNonNull(config, "Mamba configuration");

        if (config.version != version) {
            throw new IllegalArgumentException("Expected a Mamba-" + version + " configuration");
        }

        weightInit = new UniformFanInInit();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public final void build(List<Shape> inputShapes) {
        int model = inferOutputShapes(inputShapes).getFirst().last();
        int inner = model * config.expand;
        buildMixer(model, inner, inner / config.headDim);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public final void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        initProjection("in_proj", rng);
        initProjection("out_proj", rng);
        initMixer(rng);

        // Invert softplus so the initial time steps follow a log-uniform distribution
        param("dt_bias").fill(() -> {
            double timeStep = Math.exp(rng.nextDouble(
                Math.log(MIN_INITIAL_TIME_STEP), Math.log(MAX_INITIAL_TIME_STEP)));
            return Math.log(Math.expm1(timeStep));
        });
    }

    /**
     * {@inheritDoc}
     * @throws IllegalArgumentException if the sample shape or expanded model width is invalid
     */
    @Override
    public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
        requireInputCount(inputShapes.size(), 1, 1);

        Shape shape = inputShapes.getFirst();
        requireRank("input shape (without batch)", shape, 2, 2);

        if (shape.dim(0) < -1 || shape.dim(0) == 0 || shape.last() < 1) {
            throw new IllegalArgumentException("Expected positive [time, model] or [-1, model], got " + shape);
        }

        long inner = (long) shape.last() * config.expand;

        if (inner > Integer.MAX_VALUE || inner % config.headDim != 0) {
            throw new IllegalArgumentException("Expanded model width " + inner
                + " must fit in an int and be divisible by headDim " + config.headDim);
        }

        return inputShapes;
    }

    /**
     * {@inheritDoc}
     * <p>A decoding cache retains the recurrent state across chunks and the chunk output has gradients disabled.
     *
     * @param cache decoding or training cache, or {@code null} for a full pass without a cache
     * @param inputs one tensor of shape {@code [batch, time, model]}
     * @return one tensor of the same shape
     * @throws IllegalArgumentException if the input shape or device is incompatible
     * @throws IllegalStateException if the layer has not been built or decoding is out of sync
     */
    @Override
    public final Tensor[] forward(StatesCache cache, Tensor... inputs) {
        return forwardAt(cache, this, inputs);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected final Tensor[] forwardAt(StatesCache cache, Object executionKey, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 1);
        Tensor input = inputs[0];
        requireRank("input", input.shape(), 3, 3);

        Tensor inputProjection = param("in_proj");
        if (inputProjection == null) {
            throw new IllegalStateException("Build the Mamba layer before calling forward");
        }

        Device device = input instanceof GpuTensor gpu ? gpu.device() : null;

        boolean sharesDevice = device == null
            ? input instanceof CpuTensor && inputProjection instanceof CpuTensor
            : inputProjection instanceof GpuTensor weights && weights.device() == device;
        if (!sharesDevice) {
            throw new IllegalArgumentException(
                "Mamba input and weights must share a device. Move both with to(device).");
        }

        int batch = input.shapeAt(0);
        int time = input.shapeAt(1);
        Tensor outputProjection = param("out_proj");
        int inner = outputProjection.shapeAt(0);
        int heads = inner / config.headDim;

        int modelWidth = inputProjection.shapeAt(0);
        if (batch < 1 || time < 1 || input.shapeAt(2) != modelWidth) {
            throw new IllegalArgumentException(
                "Expected nonempty [batch, time, " + modelWidth + "], got " + input.shape());
        }

        MambaState state = cache != null && cache.isDecoding()
            ? cache.recurrentState(executionKey, MambaState.class, batch, time, device,
            () -> initialState(device, batch, inner, heads))
            : null;

        Tensor projected = input.matmul(inputProjection);
        Tensor out = mix(projected, inner, heads, state).matmul(outputProjection);
        return tensors(state == null ? out : out.noGrad());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public final MambaLayer copy() {
        MambaLayer copy = copyMixer();
        copyParameters(copy);
        return copy;
    }

    /**
     * Creates a mixer of the same subtype and configuration.
     *
     * @return an unbuilt mixer ready to receive copied parameters
     */
    protected abstract MambaLayer copyMixer();

    /**
     * Registers the projections and variant-specific parameters.
     *
     * @param model input and output feature width
     * @param inner expanded feature width
     * @param heads number of heads across the expanded width
     */
    protected abstract void buildMixer(int model, int inner, int heads);

    /**
     * Initializes variant-specific weights after the shared projections.
     *
     * @param rng random source used to initialize weights
     */
    protected abstract void initMixer(RandomGenerator rng);

    /**
     * Checks that a parameter fits in a tensor indexed by {@code int}.
     *
     * @param rows positive row count
     * @param columns column count
     * @throws IllegalArgumentException if the column count is nonpositive or the element count exceeds the limit
     */
    protected static void checkSize(long rows, long columns) {
        if (columns < 1 || columns > Integer.MAX_VALUE / rows) {
            throw new IllegalArgumentException(
                    "Mamba parameter exceeds the tensor size limit [" + rows + ", " + columns + "]");
        }
    }

    /**
     * Registers the shared input projection, output projection, time-step bias and skip scale.
     *
     * @param model input and output feature width
     * @param inner expanded feature width
     * @param projected width of the packed input projection
     */
    protected final void registerProj(int model, int inner, long projected) {
        checkSize(model, projected);
        int heads = inner / config.headDim;

        registerParam("in_proj", projectionWeights(model, (int) projected));
        registerParam("out_proj", projectionWeights(inner, model));
        registerParam("dt_bias", Tensors.zeros(heads));
        registerParam("D", Tensors.ones(heads));
    }

    /**
     * Registers the weights and bias of the depthwise convolution.
     *
     * @param channels channel count of the tensor to convolve
     */
    protected final void registerConv(int channels) {
        registerParam("conv_weight", Tensors.zeros(config.convWidth, channels));
        registerParam("conv_bias", Tensors.zeros(channels));
    }

    /**
     * Initializes a registered projection in logical row order.
     *
     * @param name projection parameter name
     * @param rng random source
     * @throws IllegalStateException if the parameter is missing or is not a CPU tensor
     */
    protected final void initProjection(String name, RandomGenerator rng) {
        if (!(param(name) instanceof CpuTensor weights)) {
            throw new IllegalStateException("Expected CPU projection " + name + " before initializing Mamba weights");
        }

        generateWeights(name, rng, weights.shapeAt(0), weights.shapeAt(1));
    }

    /**
     * Initializes the convolution weights and bias using the tap count as fan-in.
     *
     * @param rng random source
     */
    protected final void initConvolution(RandomGenerator rng) {
        double bound = 1 / Math.sqrt(config.convWidth);
        param("conv_weight").fill(() -> rng.nextDouble(-bound, bound));
        param("conv_bias").fill(() -> rng.nextDouble(-bound, bound));
    }

    /**
     * Applies the recurrence and gate to the packed input projection.
     *
     * @param projected packed projection of shape {@code [batch, time, projected]}
     * @param inner expanded feature width
     * @param heads number of heads across the expanded width
     * @param state mutable decoding state, or {@code null} for a full sequence
     * @return mixed features of shape {@code [batch, time, inner]}
     */
    protected abstract Tensor mix(Tensor projected, int inner, int heads, MambaState state);

    /**
     * Allocates the recurrent state for a decoding session.
     *
     * @param device target GPU, or {@code null} for CPU
     * @param batch batch size
     * @param inner expanded feature width
     * @param heads number of heads across the expanded width
     * @return the new decoding state
     */
    protected MambaState initialState(Device device, int batch, int inner, int heads) {
        int history = param("conv_weight").elements() - param("conv_bias").elements();
        return MambaState.convolution(device, batch, inner, config.stateSize, history, param("A_log"));
    }

    /**
     * Applies the causal depthwise convolution followed by SiLU.
     *
     * @param input tensor of shape {@code [batch, time, channels]}
     * @param state decoding history, or {@code null} for zero padding
     * @return a tensor with the same shape as the input
     */
    protected final Tensor convolve(Tensor input, MambaState state) {
        MambaDepthwise conv = new MambaDepthwise(state);
        Tensor weights = param("conv_weight");
        Tensor bias = param("conv_bias");

        return conv.apply(input, weights, bias).activate(Activations.SWISH.function());
    }

    /**
     * Adds the time-step bias and applies softplus.
     *
     * @param dt projected time steps with one value per head on the last axis
     * @return positive time steps
     */
    protected final Tensor timeStep(Tensor dt) {
        return dt.add(param("dt_bias")).activate(Activations.SOFTPLUS.function());
    }

    /**
     * Gets the scan decay for a convolutional mixer.
     *
     * @param state decoding state, or {@code null} to compute the CPU decay for a full sequence
     * @return the negative exponential decay on CPU or the raw log-decay parameter on GPU
     */
    protected final Tensor decay(MambaState state) {
        Tensor logDecay = param("A_log");

        // The GPU scan fuses the decay activation and its derivative
        if (logDecay instanceof GpuTensor) {
            return logDecay;
        }

        return state == null ? logDecay.map(value -> -Math.exp(value), value -> -Math.exp(value)) : state.decay();
    }

    /**
     * Runs the state-space scan and applies the skip connection and gate.
     *
     * @param state decoding state, or {@code null} for a full sequence
     * @param input recurrence input of shape {@code [batch, time, inner]}
     * @param gate gate projection with the same shape as the input
     * @param bc packed B and C projections in the layout expected by {@link MambaScan}
     * @param dt positive time steps of shape {@code [batch, time, heads]}
     * @param decay transition values in the layout expected by the scan
     * @param lambda Mamba-3 mixing coefficients, or {@code null} for Mamba-1 and Mamba-2
     * @return mixed features of shape {@code [batch, time, inner]}
     */
    protected final Tensor scan(
            MambaState state, Tensor input, Tensor gate, Tensor bc, Tensor dt, Tensor decay, Tensor lambda) {
        int batch = input.shapeAt(0);
        int time = input.shapeAt(1);
        int inner = input.shapeAt(2);
        int heads = inner / config.headDim;

        Tensor inputs = expandStreams(input, heads, "mimo_x");
        Tensor gates = expandStreams(gate, heads, "mimo_z");

        Tensor output = new MambaScan(config.version, state).apply(inputs, bc, dt, decay, lambda);
        Tensor skip = param("D").reshape(heads, 1).broadcast(new int[] {heads, config.headDim});

        output = output.add(inputs.mul(skip)).mul(gates.activate(Activations.SWISH.function()));

        if (config.mimoRank > 1) {
            output = output.mul(param("mimo_o")).sum(2, false);
        }

        return output.reshape(batch, time, inner);
    }

    private Tensor expandStreams(Tensor input, int heads, String name) {
        int batch = input.shapeAt(0);
        int time = input.shapeAt(1);

        Tensor values = input.reshape(batch, time, 1, heads, config.headDim);

        if (config.mimoRank == 1) {
            return values;
        }

        return values.broadcast(new int[] {batch, time, config.mimoRank, heads, config.headDim}).mul(param(name));
    }

    /**
     * Slices the feature axis of a batch of sequences.
     *
     * @param input tensor of shape {@code [batch, time, features]}
     * @param start first feature index, inclusive
     * @param width number of consecutive features
     * @return the selected features in the same batch and time order
     */
    protected Tensor columns(Tensor input, int start, int width) {
        return input.slice(all(), all(), interval(start, start + width));
    }

    /**
     * Applies RMS normalization over the last axis followed by a learned scale.
     *
     * @param input tensor to normalize
     * @param scale weights broadcastable to the input shape
     * @return the scaled tensor with the same shape as the input
     */
    protected Tensor rmsNormalize(Tensor input, Tensor scale) {
        return input.rmsNorm(scale, RMS_NORM_EPSILON);
    }

    /**
     * Returns the mixer configuration.
     *
     * @return the immutable configuration
     */
    public final Config config() {
        return config;
    }
}
