package org.brain4j.math.tensor;

import java.util.Arrays;
import java.util.function.Supplier;

import org.brain4j.math.Copyable;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.activation.impl.Sigmoid;
import org.brain4j.math.activation.impl.Tanh;
import org.brain4j.math.commons.D2DFunction;
import org.brain4j.math.commons.Range;
import org.brain4j.math.commons.ScalarFunction;
import org.brain4j.math.tensor.autograd.AutogradContext;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.autograd.impl.AddOperation;
import org.brain4j.math.tensor.autograd.impl.DivOperation;
import org.brain4j.math.tensor.autograd.impl.ExtremumOperation;
import org.brain4j.math.tensor.autograd.impl.MapOperation;
import org.brain4j.math.tensor.autograd.impl.MulOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarPowOperation;
import org.brain4j.math.tensor.autograd.impl.SubOperation;
import org.brain4j.math.tensor.autograd.impl.TensorPowOperation;

/**
 * Represents a multidimensional array with elementwise operations, matrix products and gradient tracking.
 * Create tensors with {@link Tensors} and use {@link #withGrad()} to track differentiable operations.
 */
public interface Tensor extends Iterable<Float>, Copyable<Tensor> {

    /**
     * Returns the size of an axis, wrapping the index modulo the rank.
     *
     * @param index axis index, with {@code -1} denoting the last axis
     * @return the axis length
     */
    int shapeAt(int index);

    /**
     * Returns the lengths of the tensor axes in logical order.
     *
     * @return the tensor shape
     */
    Shape shape();

    /**
     * Returns the tensor values as a flat array that may share storage with this tensor.
     * On the CPU, requesting data from a lazy transpose replaces its buffer and strides with a row-major layout.
     *
     * @return the array of tensor values
     */
    float[] data();

    /**
     * Returns the current distance in elements between adjacent entries on each axis.
     * Read the strides after calling {@link #data()} if that call materializes a transpose.
     *
     * @return the strides in axis order
     */
    int[] strides();

    /**
     * Converts the tensor data to a byte array.
     * @return a byte array
     */
    byte[] toByteArray();

    /**
     * Computes the storage offset using the current strides.
     *
     * @param indices one coordinate per axis
     * @return the offset in elements
     * @throws IllegalArgumentException if the number of coordinates differs from the rank
     * @throws IndexOutOfBoundsException if a coordinate is outside its axis
     */
    int linearIndex(int... indices);

    /**
     * Gets the value at the specified indices in the tensor.
     * @param indices the indices for which the value is requested
     * @return the value at the specified indices
     */
    float get(int... indices);

    /**
     * Sets the value at the specified indices in the tensor.
     * @param value the value to set
     * @param indices the indices where the value should be set
     * @return this tensor
     */
    Tensor set(float value, int... indices);

    /**
     * Sets the value at the specified indices in the tensor.
     * @param value the value to set
     * @param indices the indices where the value should be set
     * @return this tensor
     */
    default Tensor set(double value, int... indices) {
        return set((float) value, indices);
    }

    /**
     * Returns the number of dimensions (rank) of this tensor.
     * <p>
     * For example:
     * <ul>
     *   <li>A scalar has rank 0
     *   <li>A vector has rank 1
     *   <li>A matrix has rank 2
     *   <li>A 3D tensor has rank 3
     * </ul>
     *
     * @return number of dimensions
     */
    int rank();

    /**
     * Returns the total number of elements in this tensor.
     * <p>
     * This is equal to the product of all dimension sizes.
     * For example, a 2x3x4 tensor contains 24 elements.
     *
     * @return total number of elements
     */
    int elements();

    /**
     * Returns the linear index of the maximum value in this tensor.
     * <p>
     * For multi-dimensional tensors, returns the index in flattened (row-major)
     * order. For example, in a 2x3 matrix, position (1,2) would return index 5.
     *
     * @return linear index of maximum element
     */
    int argmax();

    /**
     * Moves this tensor to the specified compute device.
     * <p>
     * If the tensor is already on the target device, returns this tensor.
     * Otherwise creates a new tensor on the target device with a copy of the data.
     *
     * @param device target device (Device or null for CPU)
     * @return tensor on the target device
     */
    Tensor to(Object device);

    /**
     * Adds another tensor in place. This mutation is not recorded by autograd.
     * @param other the tensor to add
     * @return this tensor
     */
    Tensor addHere(Tensor other);

    /**
     * Adds two tensors into a new result and records the operation if either input tracks gradients.
     * @param other the tensor to add
     * @return a new tensor with the result
     */
    default Tensor add(Tensor other) {
        return usesGrad() || other.usesGrad() ? forward(new AddOperation(), other) : copy().addHere(other);
    }

    /**
     * Adds a constant in place. This mutation is not recorded by autograd.
     * @param value the constant value to add
     * @return this tensor
     */
    Tensor addHere(double value);

    /**
     * Adds a constant into a new result, preserving gradient tracking.
     * @param value the constant value to add
     * @return a new tensor with the result
     */
    default Tensor add(double value) {
        return usesGrad() ? forward(new ScalarArithmeticOperation(ScalarArithmeticOperation.Kind.ADD, value)) : copy().addHere(value);
    }

    /**
     * Subtracts another tensor in place. This mutation is not recorded by autograd.
     * @param other the tensor to subtract
     * @return this tensor
     */
    Tensor subHere(Tensor other);

    /**
     * Subtracts tensors into a new result and records the operation if either input tracks gradients.
     * @param other the tensor to subtract
     * @return a new tensor with the result
     */
    default Tensor sub(Tensor other) {
        return usesGrad() || other.usesGrad() ? forward(new SubOperation(), other) : copy().subHere(other);
    }

    /**
     * Subtracts a constant in place. This mutation is not recorded by autograd.
     * @param value the constant value to subtract
     * @return this tensor
     */
    Tensor subHere(double value);

    /**
     * Subtracts a constant into a new result, preserving gradient tracking.
     * @param value the constant value to subtract
     * @return a new tensor with the result
     */
    default Tensor sub(double value) {
        return usesGrad() ? forward(new ScalarArithmeticOperation(ScalarArithmeticOperation.Kind.SUBTRACT, value)) : copy().subHere(value);
    }

    /**
     * Multiplies by another tensor in place. This mutation is not recorded by autograd.
     * @param other the tensor to multiply
     * @return this tensor
     */
    Tensor mulHere(Tensor other);

    /**
     * Multiplies tensors into a new result and records the operation if either input tracks gradients.
     * @param other the tensor to multiply
     * @return a new tensor with the result
     */
    default Tensor mul(Tensor other) {
        return usesGrad() || other.usesGrad() ? forward(new MulOperation(), other) : copy().mulHere(other);
    }

    /**
     * Multiplies by a constant in place. This mutation is not recorded by autograd.
     * @param value the constant value to multiply
     * @return this tensor
     */
    Tensor mulHere(double value);

    /**
     * Multiplies by a constant into a new result, preserving gradient tracking.
     * @param value the constant value to multiply
     * @return a new tensor with the result
     */
    default Tensor mul(double value) {
        return usesGrad() ? forward(new ScalarArithmeticOperation(ScalarArithmeticOperation.Kind.MULTIPLY, value)) : copy().mulHere(value);
    }

    /**
     * Divides by another tensor in place. This mutation is not recorded by autograd.
     * @param other the tensor to divide by
     * @return this tensor
     */
    Tensor divHere(Tensor other);

    /**
     * Divides tensors into a new result and records the operation if either input tracks gradients.
     * @param other the tensor to divide by
     * @return a new tensor with the result
     */
    default Tensor div(Tensor other) {
        return usesGrad() || other.usesGrad() ? forward(new DivOperation(), other) : copy().divHere(other);
    }

    /**
     * Divides by a constant in place. This mutation is not recorded by autograd.
     * @param value the constant value to divide by
     * @return this tensor
     */
    Tensor divHere(double value);

    /**
     * Divides by a constant into a new result, preserving gradient tracking.
     * @param value the constant value to divide by
     * @return a new tensor with the result
     */
    default Tensor div(double value) {
        return usesGrad() ? forward(new ScalarArithmeticOperation(ScalarArithmeticOperation.Kind.DIVIDE, value)) : copy().divHere(value);
    }

    /**
     * Raises each element to a scalar power in place, without recording autograd.
     * @param value the exponent
     * @return this tensor
     */
    Tensor powHere(double value);

    /**
     * Raises each element to a scalar power.
     *
     * @param value the exponent
     * @return a new tensor of elementwise powers
     */
    default Tensor pow(double value) {
        return usesGrad() ? forward(new ScalarPowOperation(value)) : copy().powHere(value);
    }

    /**
     * Raises each element to a tensor exponent in place, without recording autograd.
     * @param other the tensor containing the exponents
     * @return this tensor
     */
    Tensor powHere(Tensor other);

    /**
     * Raises each element to the corresponding exponent in {@code other}.
     *
     * @param other exponents broadcast against the input values
     * @return a new tensor of elementwise powers
     */
    default Tensor pow(Tensor other) {
        if (usesGrad() || other.usesGrad()) {
            return forward(new TensorPowOperation(), other);
        }

        return copy().powHere(other);
    }

    /**
     * Replaces each element with its square root in place.
     *
     * @return this tensor
     */
    Tensor sqrtHere();

    /**
     * Computes the square root of each element.
     *
     * @return a new tensor of square roots
     */
    default Tensor sqrt() {
        return pow(0.5);
    }

    /**
     * Flattens the tensor into a vector.
     *
     * @return a tensor of shape {@code [elements()]}
     */
    Tensor flatten();

    /**
     * Multiplies matrices of shape {@code [m, n]} by matrices of shape {@code [n, p]} on the last two axes.
     * Batch axes align from the right and must have equal lengths unless one is missing or has length one.
     *
     * <p>For example, multiplying {@code [5, 1, 2, 3]} by {@code [6, 3, 4]} gives {@code [5, 6, 2, 4]}.
     *
     * @param other the right operand, with at least two axes
     * @return the product with the broadcast batch shape followed by {@code [m, p]}
     * @throws IllegalArgumentException if either rank is below two, the inner dimensions differ,
     *     the batch axes are incompatible, or the CPU result exceeds the array size limit
     * @see #transpose()
     */
    Tensor matmul(Tensor other);

    /**
     * Projects the last axis and adds a bias, preserving gradient tracking.
     *
     * @param weights right operand of the matrix product
     * @param bias shift per output feature, or {@code null} for a bias-free projection
     * @return the projected tensor
     */
    default Tensor linear(Tensor weights, Tensor bias) {
        Tensor product = matmul(weights);

        if (bias == null) {
            return product;
        }

        // Checks for [..., N] + [N]
        if (!product.usesGrad() && !bias.usesGrad() && bias.rank() == 1 && bias.elements() == product.shapeAt(-1)) {
            return product.addHere(bias);
        }

        return product.add(bias);
    }

    /**
     * Computes a convolution between this tensor and the specified kernel.
     * <p>
     * Convolution works through the usage of Im2Col, supports multiple dimensions and broadcasting.
     * <p>
     * Formally, if this tensor has shape {@code [..., channels, h, w]} and kernel has shape {@code [..., channels, h, w]}, then
     * the result will have shape {@code [..., h_out, w_out]}.
     * <strong>For example:</strong>
     * <blockquote><pre>
     *     // A has shape [3, 15, 15], B has shape [3, 4, 4]
     *     A.convolve(B); // returns shape [12, 12]
     *
     *     // A has shape [16, 3, 64, 64], B has shape [3, 7, 7]
     *     A.convolve(B); // returns shape [16, 58, 58]
     *
     *     // A has shape [16, 3, 64, 64], B has shape [32, 7, 7]
     *     A.convolve(B); // returns [16, 32, 58, 58]
     * </pre></blockquote>
     *
     * @param kernel the kernel tensor to use for convolution.
     * @return a new tensor resulting from the convolution.
     * @throws IllegalArgumentException if tensor dimensions are not compatible.
     */
    Tensor convolve(Tensor kernel);

    /**
     * Computes a convolution between this tensor and the specified kernel with a configurable stride.
     *
     * @param kernel the kernel tensor to use for convolution
     * @param stride the stride to apply on both spatial dimensions
     * @return a new tensor resulting from the convolution
     */
    Tensor convolve(Tensor kernel, int stride);

    /**
     * Performs a layer normalization along this tensor.
     * @param epsilon the epsilon to avoid division by zero
     * @return the current tensor
     */
    Tensor layerNormHere(double epsilon);

    /**
     * Normalizes each slice along the last axis using its mean and variance.
     *
     * @param epsilon value added to the variance before taking the square root
     * @return a new tensor of normalized values
     */
    default Tensor layerNorm(double epsilon) {
        Tensor average = mean(-1, true);
        Tensor centered = sub(average);
        Tensor variance = centered.mul(centered).mean(-1, true);
        return centered.div(variance.add(epsilon).sqrt());
    }

    /**
     * Computes the Euclidean distance between this tensor and the given one.
     * Both tensors must have the same shape.
     *
     * @param other the tensor to compare against
     * @return the distance as a differentiable scalar tensor
     * @throws IllegalArgumentException if shapes do not match
     */
    default Tensor distance(Tensor other) {
        return distanceSquared(other).sqrt();
    }

    /**
     * Computes the squared Euclidean distance between this tensor and the given one.
     * Both tensors must have the same shape.
     *
     * @param other the tensor to compare against
     * @return the distance as a differentiable scalar tensor
     * @throws IllegalArgumentException if shapes do not match
     */
    default Tensor distanceSquared(Tensor other) {
        if (!Arrays.equals(shape().dims(), other.shape().dims())) {
            throw new IllegalArgumentException("Distance requires tensors with the same shape");
        }

        return sub(other).pow(2).sum();
    }

    /**
     * Squeezes the tensor by removing all dimensions which are equal to one.
     * @return the squeezed tensor
     */
    Tensor squeeze();

    /**
     * Squeezes the tensor by removing the select dimension if it's equal to one
     * @param dimension the dimension to remove
     * @return the squeezed tensor
     */
    Tensor squeeze(int dimension);

    /**
     * Unsqueezes the tensor by adding a dimension with one at the start.
     * @return the unsqueezed tensor
     */
    Tensor unsqueeze();

    /**
     * Broadcasts this tensor to match another shape.
     * @param targetShape the wanted shape
     * @return a copy of the current tensor, with the target shape
     */
    Tensor broadcast(int[] targetShape);

    /**
     * Broadcasts this tensor to match the shape of the other tensor.
     * @param other the other tensor
     * @return a copy of the current tensor, with the same shape as the other one
     */
    Tensor broadcastLike(Tensor other);

    /**
     * Unsqueezes the tensor by adding a dimension with one at the specified dimension
     * @param dimension the dimension index
     * @return the unsqueezed tensor
     */
    Tensor unsqueeze(int dimension);

    /**
     * Swaps the last two axes, treating a vector as a single row.
     * On the CPU, a contiguous matrix batch shares storage with its transpose until the view is materialized.
     *
     * @return the transposed tensor
     * @see #data()
     */
    Tensor transpose();

    /**
     * Swaps two axes while preserving the order of the remaining axes.
     * On the CPU, swapping the last two axes of contiguous matrices produces a lazy view.
     *
     * @param dim1 first zero-based axis
     * @param dim2 second zero-based axis
     * @return the tensor with the selected axes exchanged
     * @see #transpose()
     */
    Tensor transpose(int dim1, int dim2);

    /**
     * Checks whether the storage layout represents a pending transpose.
     *
     * @return {@code true} while the tensor uses transposed strides
     */
    boolean transposed();

    /**
     * Computes the sum over all elements.
     *
     * @return a scalar tensor
     */
    default Tensor sum() {
        return flatten().sum(0, false);
    }

    /**
     * Computes the arithmetic mean over all elements.
     *
     * @return a scalar tensor
     */
    default Tensor mean() {
        return sum().div(elements());
    }

    /**
     * Computes the population variance over all elements.
     *
     * @return a scalar tensor
     */
    default Tensor variance() {
        Tensor centered = sub(mean());
        return centered.mul(centered).mean();
    }

    /**
     * Computes the maximum over all elements.
     *
     * @return a scalar tensor
     */
    default Tensor max() {
        var operation = new ExtremumOperation(true);
        return usesGrad() ? forward(operation) : operation.compute(this);
    }

    /**
     * Computes the minimum over all elements.
     *
     * @return a scalar tensor
     */
    default Tensor min() {
        var operation = new ExtremumOperation(false);
        return usesGrad() ? forward(operation) : operation.compute(this);
    }

    /**
     * Computes the sum of elements along the specified dimension.
     *
     * @param dim the dimension along which to sum the elements, -1 to specify the last dimension
     * @param keepDim if true, retains the reduced dimension with size 1; otherwise, the dimension is removed
     * @return a new tensor containing the sum along the specified dimension
     *
     * The reduction is recorded when the input tracks gradients.
     */
    Tensor sum(int dim, boolean keepDim);

    /**
     * Computes the mean of elements along the specified dimension.
     *
     * @param dim the dimension along which to compute the mean, -1 to specify the last dimension
     * @param keepDim if true, retains the reduced dimension with size 1; otherwise, the dimension is removed
     * @return a new tensor containing the mean along the specified dimension
     *
     * The reduction is recorded when the input tracks gradients.
     */
    Tensor mean(int dim, boolean keepDim);

    /**
     * Computes the variance of elements along the specified dimension.
     * @param dim the dimension along which to compute the mean, -1 to specify the last dimension
     * @param keepDim if true, retains the reduced dimension with size 1; otherwise, the dimension is removed
     * @return a new tensor containing the variance along the specified dimension
     */
    Tensor variance(int dim, boolean keepDim);

    /**
     * Computes the variance of elements along the specified dimension with a specified mean tensor.
     * @param mean a tensor representing the mean of this tensor.
     * @param dim the dimension along which to compute the mean, -1 to specify the last dimension
     * @param keepDim if true, retains the reduced dimension with size 1; otherwise, the dimension is removed
     * @return a new tensor containing the variance along the specified dimension
     */
    Tensor variance(Tensor mean, int dim, boolean keepDim);

    /**
     * Computes the sign of each element in the tensor.
     * <p>
     * The sign is -1 for negative values, 0 for zero, and 1 for positive values.
     *
     * @return a new tensor with the sign of each element
     */
    Tensor sign();

    /**
     * Applies sign in place, without recording autograd.
     *
     * @return this tensor
     */
    Tensor signHere();

    /**
     * Reshapes the tensor, materializing a pending CPU transpose if necessary.
     *
     * @param newShape dimensions preserving the total number of elements
     * @return the reshaped tensor, which may share storage with this tensor
     * @throws IllegalArgumentException if the element count changes
     */
    Tensor reshape(int... newShape);

    /**
     * Concatenates this tensor with another tensor along the last dimension.
     * For this method to work, tensors must have shape <code>[..., a, b]</code> with the same <code>a</code>.
     * @param other the tensor to concatenate
     * @return a new concatenated tensor
     */
    Tensor concat(Tensor other);

    /**
     * Concatenates two tensors along the specified axis.
     *
     * @param other a tensor with matching lengths on all other axes
     * @param dimension axis to extend, counting from the end for negative indices
     * @return a new concatenated tensor
     */
    Tensor concat(Tensor other, int dimension);

    /**
     * Activates all the elements of this tensor using the specified activation function.
     * @param activation the activation function
     * @return a new activated tensor
     */
    Tensor activate(Activation activation);

    /**
     * Applies the activation in place, without recording autograd.
     *
     * @param activation function that must preserve the input shape
     * @return this tensor
     */
    Tensor activateHere(Activation activation);

    /**
     * Selects a sub-tensor from this tensor, given the specified dimension
     * and index.
     *
     * @param dim the dimension to select from
     * @param index the index in the specified dimension to select
     * @return a new tensor with the selected values
     */
    Tensor select(int dim, int index);

    /**
     * Slices the tensor according to the specified ranges for each dimension.
     *
     * @param ranges the ranges specifying the slice for each dimension
     * @return a new tensor containing the sliced data
     * @throws IllegalArgumentException if more ranges are specified than the number of dimensions
     */
    Tensor slice(Range... ranges);

    /**
     * Replaces each element with the value returned by the function.
     *
     * @param function scalar mapping safe to apply in parallel
     * @return this tensor
     */
    Tensor mapHere(D2DFunction function);

    /**
     * Applies a scalar function to each element.
     *
     * @param function scalar mapping safe to apply in parallel
     * @return a new tensor of mapped values
     * @throws IllegalStateException if gradients are enabled and the function has no known derivative
     * @see ScalarFunction
     * @see #map(D2DFunction, D2DFunction)
     */
    default Tensor map(D2DFunction function) {
        if (function instanceof ScalarFunction named) {
            return map(named, named.derivative());
        }

        if (usesGrad()) {
            throw new IllegalStateException("A derivative is required to map a tensor that tracks gradients");
        }

        return copy().mapHere(function);
    }

    /**
     * Applies a scalar function to each element and uses its derivative for backpropagation.
     *
     * @param function scalar mapping safe to apply in parallel
     * @param derivative slope of the mapping at each input value
     * @return a new tensor of mapped values
     */
    default Tensor map(D2DFunction function, D2DFunction derivative) {
        return usesGrad() ? forward(new MapOperation(function, derivative))
            : copy().mapHere(function);
    }

    /**
     * Sets all elements of this tensor to the given value.
     * @param value the value to fill the tensor with
     * @return the current tensor
     */
    Tensor fill(float value);

    /**
     * Fills the tensor with the values generated by the given supplier.
     * @param supplier the supplier of values
     * @return the current tensor
     */
    Tensor fill(Supplier<Double> supplier);

    /**
     * Gets the autograd context for this tensor.
     * @return the autograd context instance
     */
    AutogradContext autogradContext();

    /**
     * Updates the autograd context instance for this tensor.
     * @param autogradContext the new autograd context
     */
    void setAutogradContext(AutogradContext autogradContext);

    /**
     * Enables autograd for this tensor.
     * @return the current tensor
     */
    Tensor withGrad();

    /**
     * Disables autograd for this tensor.
     * @return the current tensor
     */
    Tensor noGrad();

    /**
     * Returns whether this tensor uses autograd.
     * @return true if this tensor uses autograd, false otherwise
     */
    boolean usesGrad();

    /**
     * Zeros the gradient for this tensor.
     */
    void zeroGrad();

    /**
     * Gets the gradient for this tensor.
     * @return the gradient of this tensor
     */
    Tensor grad();

    /**
     * Computes the backward pass for this tensor.
     */
    void backward();

    /**
     * Computes the backward pass for this tensor with the specified gradient.
     * @param gradOutput the gradient
     */
    void backward(Tensor gradOutput);

    /**
     * Executes the specified operation on this tensor.
     * @param operation the operation to execute
     * @return the resulting tensor from the operation
     */
    Tensor forward(Operation operation);

    /**
     * Executes the specified operation on this tensor and the specified other tensor.
     * @param operation the operation to execute
     * @param other the other tensor
     * @return the resulting tensor from the operation
     */
    Tensor forward(Operation operation, Tensor other);

    /**
     * Executes the specified operation on this tensor and the specified other tensors.
     * @param operation the operation to execute
     * @param others the other tensors
     * @return the resulting tensor from the operation
     */
    Tensor forward(Operation operation, Tensor... others);

    /**
     * Normalizes the last axis and applies a learned scale and bias.
     *
     * @param weight scale for each feature
     * @param bias shift for each feature
     * @param epsilon value added to the variance for numerical stability
     * @return a new tensor of scaled and shifted values
     */
    Tensor layerNorm(Tensor weight, Tensor bias, double epsilon);

    /**
     * Applies weighted layer normalization in place.
     *
     * @param weight scale for each feature
     * @param bias shift for each feature
     * @param epsilon value added to the variance before taking the square root
     * @return this tensor
     */
    Tensor layerNormHere(Tensor weight, Tensor bias, double epsilon);

    /**
     * Normalizes the last axis by its root mean square and applies a learned scale.
     *
     * @param weight scale for each feature
     * @param epsilon value added to the mean square for numerical stability
     * @return a new tensor of scaled values
     */
    Tensor rmsNorm(Tensor weight, double epsilon);

    /**
     * Applies RMS normalization in place.
     *
     * @param weight scale for each feature
     * @param epsilon value added to the mean square for numerical stability
     * @return this tensor
     */
    Tensor rmsNormHere(Tensor weight, double epsilon);

    /**
     * Looks up the embedding for each token ID in this tensor.
     *
     * @param table embedding matrix indexed by token ID
     * @return the embeddings in input order
     */
    Tensor gather(Tensor table);

    /**
     * Computes the maximum within each spatial window.
     *
     * @param windowHeight number of rows per window
     * @param windowWidth number of columns per window
     * @param stride distance between successive windows
     * @return the pooled tensor
     */
    Tensor maxPool(int stride, int windowHeight, int windowWidth);

    /**
     * Flips the tensor by 180 degrees.
     * @return a new flipped tensor
     */
    Tensor flip();

    /**
     * Flips the last two axes in place, or the only axis of a vector.
     *
     * @return this tensor
     */
    Tensor flipHere();

    /**
     * Applies softmax to the tensor with a default temperature of 1.
     * @return a new soft-maxed tensor
     */
    Tensor softmax();

    /**
     * Applies softmax to the tensor with the specified temperature.
     * @param temperature a parameter indicating how much to smooth the distribution
     * @return a new soft-maxed tensor
     */
    Tensor softmax(double temperature);

    /**
     * Applies last-axis softmax in place, without recording autograd.
     *
     * @param temperature positive divisor applied to the logits
     * @return this tensor
     */
    Tensor softmaxHere(double temperature);

    /**
     * Applies softmax in place with temperature 1.
     *
     * @return this tensor
     */
    default Tensor softmaxHere() {
        return softmaxHere(1.0);
    }

    /**
     * Gets a string containing all the values of this tensor in the specified format.
     * @param format the string format
     * @return the tensor values on a string
     */
    String toString(String format);

    private Tensor activateAuto(Activation function) {
        return activate(function);
    }

    /**
     * Computes the ReLU activation on this tensor.
     * @return a copy of this tensor with the activated values
     */
    default Tensor relu() {
        return activateAuto(new ReLU());
    }

    /**
     * Applies ReLU in place without recording autograd.
     *
     * @return this tensor
     */
    default Tensor reluHere() {
        return activateHere(new ReLU());
    }

    /**
     * Computes the Sigmoid activation on this tensor.
     * @return a copy of this tensor with the activated values
     */
    default Tensor sigmoid() {
        return activateAuto(new Sigmoid());
    }

    /**
     * Applies sigmoid in place without recording autograd.
     *
     * @return this tensor
     */
    default Tensor sigmoidHere() {
        return activateHere(new Sigmoid());
    }

    /**
     * Computes the Tanh activation on this tensor.
     * @return a copy of this tensor with the activated values
     */
    default Tensor tanh() {
        return activateAuto(new Tanh());
    }

    /**
     * Applies tanh in place without recording autograd.
     *
     * @return this tensor
     */
    default Tensor tanhHere() {
        return activateHere(new Tanh());
    }

    /**
     * Moves this tensor back to CPU memory.
     * @return the tensor on CPU
     */
    default Tensor cpu() {
        return to(null);
    }
}
