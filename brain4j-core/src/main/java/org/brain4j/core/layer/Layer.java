package org.brain4j.core.layer;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.random.RandomGenerator;

import org.brain4j.core.model.ModelBlock;
import org.brain4j.core.training.optimizer.Optimizer;
import org.brain4j.core.training.updater.Updater;
import org.brain4j.math.Copyable;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.Linear;
import org.brain4j.math.clipper.GradientClipper;
import org.brain4j.math.clipper.impl.HardClipper;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;
import org.brain4j.math.weightsinit.WeightInit;

/**
 * Parametric transformation applied to input tensors.
 * Use it as the building block for sequential and graph models.
 *
 * <p>Layer input shapes in a model describe individual samples. The tensors
 * passed to a model for execution include the leading batch axis.
 */
public abstract class Layer implements Copyable<Layer>, ModelBlock {

    protected final Map<String, Tensor> parameters;

    protected GradientClipper clipper;
    protected Activation activation;
    protected WeightInit weightInit;
    protected boolean frozen;

    /**
     * Creates a layer with a linear activation.
     */
    public Layer() {
        this(new Linear());
    }

    /**
     * Creates a layer with the given activation.
     */
    public Layer(Activation activation) {
        this.parameters = new HashMap<>();
        this.clipper = new HardClipper(5);
        this.activation = activation;
        this.weightInit = activation.defaultWeightInit();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void appendTo(List<Layer> layers) {
        layers.add(this);
    }

    /**
     * Allocates parameters from the given input shapes.
     */
    public abstract void build(List<Shape> inputShapes);

    /**
     * Initializes parameters from the given input shapes and RNG.
     */
    public abstract void initWeights(List<Shape> inputShapes, RandomGenerator rng);

    /**
     * Infers output shapes from the given input shapes.
     *
     * @return the inferred output shapes
     */
    public abstract List<Shape> inferOutputShapes(List<Shape> inputShapes);

    /**
     * Runs a forward pass on a single input.
     *
     * @return the output tensor
     */
    public Tensor forward(StatesCache cache, Tensor input) {
        return forward(cache, new Tensor[] { input })[0];
    }

    /**
     * Runs a forward pass on the given inputs.
     *
     * @return the output tensors
     */
    public abstract Tensor[] forward(StatesCache cache, Tensor... inputs);

    /**
     * Runs the layer at a specific graph node so stateful layers can distinguish shared weights from shared state.
     *
     * @param cache cache for the current model invocation
     * @param executionKey identity of this use of the layer
     * @param inputs forward inputs
     * @return the output tensors
     */
    protected Tensor[] forwardAt(StatesCache cache, Object executionKey, Tensor... inputs) {
        return forward(cache, inputs);
    }

    /** Validates the number of inputs for a layer. */
    protected void requireInputCount(int actual, int min, int max) {
        if (actual < min || actual > max) {
            String expected = min == max ? Integer.toString(min) : min + " to " + max;
            throw new IllegalArgumentException(getClass().getSimpleName() + ": expected " + expected
                + " inputs, got " + actual);
        }
    }

    /** Validates a shape rank and reports the input name and actual shape. */
    protected void requireRank(String input, Shape shape, int min, int max) {
        if (shape.rank() < min || shape.rank() > max) {
            String expected = min == max ? Integer.toString(min)
                : max == Integer.MAX_VALUE ? "at least " + min : min + " to " + max;
            throw new IllegalArgumentException(getClass().getSimpleName() + ": " + input
                + " must have rank " + expected + ", got " + shape.rank() + " (shape " + shape + ")");
        }
    }

    /**
     * Wraps the given values into an output array.
     *
     * @return the wrapped values
     */
    protected Tensor[] tensors(Tensor... values) {
        return values;
    }

    /**
     * Enables gradient tracking on all parameters.
     */
    public void initAutoGrad() {
        for (Tensor param : parameters.values()) {
            param.withGrad();
        }
    }

    /**
     * Allocates zero-filled projection weights, optionally stored by column for SIMD multiplication.
     *
     * @param input number of incoming features
     * @param output number of projected features
     * @return a tensor of shape {@code [input, output]}
     */
    protected static Tensor projectionWeights(int input, int output) {
        if (input >= 64 && output >= 4 && DeviceUtils.isSimdAvailable()) {
            return Tensors.zeros(output, input).transpose();
        }

        return Tensors.zeros(input, output);
    }

    /**
     * Fills the named parameter in logical row order, preserving seeded values across storage layouts.
     *
     * @param id the parameter name (must exist)
     * @param rng the random source
     * @param input the fan-in size
     * @param output the fan-out size
     * @throws IllegalArgumentException if the parameter is missing
     */
    public void generateWeights(String id, RandomGenerator rng, int input, int output) {
        Tensor param = parameters.get(id);

        if (param == null) {
            throw Commons.illegalArgument("No parameter with id '%s' was found!", id);
        }

        if (param instanceof CpuTensor cpu && cpu.transposed() && cpu.rank() == 2) {
            float[] packed = cpu.matrixData();
            int rows = cpu.shapeAt(0);
            int cols = cpu.shapeAt(1);

            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    packed[j * rows + i] = (float) weightInit.generate(rng, input, output);
                }
            }

            return;
        }

        float[] data = param.data();

        for (int i = 0; i < data.length; i++) {
            data[i] = (float) weightInit.generate(rng, input, output);
        }
    }

    /**
     * Copies parameters into the given layer, preserving gradient flags and packed CPU layouts.
     *
     * @param other the target layer
     */
    public void copyParameters(Layer other) {
        Map<String, Tensor> newParameters = new HashMap<>();
        parameters.forEach((k, v) -> {
            Tensor copy = copyStable(v);

            if (v.usesGrad()) {
                copy.withGrad();
            } else {
                copy.noGrad();
            }

            newParameters.put(k, copy);
        });

        other.parameters.clear();
        other.parameters.putAll(newParameters);
        other.frozen = this.frozen;
        other.activation = activation;
        other.weightInit = weightInit;
        other.clipper = clipper;
    }

    /**
     * Moves parameters to the given device.
     *
     * @param device the target device ({@code null} for CPU)
     * @return this layer for chaining
     */
    public Layer to(Device device) {
        Map<String, Tensor> newParameters = new HashMap<>();
        parameters.forEach((k, v) -> {
            Tensor moved = device == null ? v.to(null) : copyStable(v, device);

            if (v.usesGrad()) {
                moved.withGrad();
            } else {
                moved.noGrad();
            }

            newParameters.put(k, moved);
        });

        parameters.clear();
        parameters.putAll(newParameters);
        return this;
    }

    private static Tensor copyStable(Tensor tensor) {
        if (tensor instanceof GpuTensor gpuTensor) {
            return GpuTensor.persistent(tensor, gpuTensor.device());
        }

        if (tensor instanceof CpuTensor cpu && cpu.transposed()) {
            return cpu.packedCopy();
        }

        return tensor.copy();
    }

    private static Tensor copyStable(Tensor tensor, Device device) {
        if (tensor instanceof GpuTensor gpuTensor
            && gpuTensor.device() == device
            && gpuTensor.isPersistent()) {
            return tensor;
        }

        return GpuTensor.persistent(tensor, device);
    }

    /**
     * Connects this layer to the given inputs.
     *
     * @return the output node
     */
    public Node apply(Node... inputs) {
        return new Node(this, List.of(inputs));
    }

    /**
     * Registers a trainable parameter.
     *
     * @param name the parameter name (not null)
     * @param param the parameter tensor
     */
    public void registerParam(String name, Tensor param) {
        parameters.put(name, param);
    }

    /**
     * Returns the parameter with the given name.
     *
     * @return the parameter, or {@code null} if missing
     */
    public Tensor param(String name) {
        return parameters.get(name);
    }

    /**
     * Clears gradients of all parameters.
     */
    public void resetGrad() {
        for (Tensor parameter : parameters.values()) {
            parameter.zeroGrad();
        }
    }

    /**
     * Freezes parameters by disabling gradient tracking.
     *
     * @return this layer for chaining
     */
    public Layer freeze() {
        frozen = true;
        parameters.replaceAll((k, v) -> v.noGrad());

        return this;
    }

    /**
     * Unfreezes parameters by enabling gradient tracking.
     *
     * @return this layer for chaining
     */
    public Layer unfreeze() {
        frozen = false;
        parameters.replaceAll((k, v) -> v.withGrad());

        return this;
    }

    /**
     * Counts elements of parameters with gradient tracking enabled.
     *
     * @return the trainable parameter count
     */
    public int calculateTrainableParams() {
        return parameters.values()
            .stream()
            .filter(Tensor::usesGrad)
            .mapToInt(Tensor::elements)
            .sum();
    }

    /**
     * Counts elements of all parameters.
     *
     * @return the total parameter count
     */
    public int calculateTotalParameters() {
        return parameters.values()
            .stream()
            .mapToInt(Tensor::elements)
            .sum();
    }

    /**
     * Returns all registered parameters.
     *
     * @return the parameter map
     */
    public Map<String, Tensor> parameters() {
        return parameters;
    }

    /**
     * Returns the gradient clipper.
     *
     * @return the active clipper
     */
    public GradientClipper clipper() {
        return clipper;
    }

    /**
     * Replaces the gradient clipper.
     *
     * @return this layer for chaining
     */
    public Layer clipper(GradientClipper clipper) {
        this.clipper = clipper;
        return this;
    }

    /**
     * Returns the activation function.
     *
     * @return the active activation
     */
    public Activation activation() {
        return activation;
    }

    /**
     * Replaces the activation function.
     *
     * @return this layer for chaining
     */
    public Layer activation(Activation activation) {
        this.activation = activation;
        return this;
    }

    /**
     * Returns the weight initializer.
     *
     * @return the active initializer
     */
    public WeightInit weightInit() {
        return weightInit;
    }

    /**
     * Replaces the weight initializer.
     *
     * @return this layer for chaining
     */
    public Layer weightInit(WeightInit weightInit) {
        this.weightInit = weightInit;
        return this;
    }

    /**
     * Checks whether parameters are frozen.
     *
     * @return {@code true} if gradient tracking is disabled
     */
    public boolean frozen() {
        return frozen;
    }

    /**
     * Applies optimizer and updater steps to parameter gradients using a single sample.
     */
    public void backward(Updater updater, Optimizer optimizer) {
        backward(updater, optimizer, 1);
    }

    /**
     * Applies optimizer and updater steps to parameter gradients.
     *
     * @param samples number of samples in the current batch
     */
    public void backward(Updater updater, Optimizer optimizer, int samples) {
        for (Tensor parameter : parameters.values()) {
            Tensor grad = parameter.grad();

            if (grad == null) {
                continue;
            }

            while (grad.rank() > parameter.rank()) {
                grad = grad.sum(0, false);
            }

            Tensor optimized = optimizer.step(parameter, grad, samples);

            clipper.clip(optimized);
            updater.change(parameter, optimized);
        }
    }
}
