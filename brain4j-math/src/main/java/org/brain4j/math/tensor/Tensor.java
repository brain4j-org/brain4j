package org.brain4j.math.tensor;

import java.util.Arrays;
import org.brain4j.math.tensor.autograd.impl.ExtremumOperation;
import org.brain4j.math.tensor.autograd.impl.MapOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarPowOperation;
import org.brain4j.math.tensor.autograd.impl.TensorPowOperation;

import java.util.function.Supplier;

import org.brain4j.math.Copyable;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.activation.impl.Sigmoid;
import org.brain4j.math.activation.impl.Tanh;
import org.brain4j.math.commons.D2DFunction;
import org.brain4j.math.commons.Range;
import org.brain4j.math.tensor.autograd.AutogradContext;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.autograd.impl.ActivationOperation;
import org.brain4j.math.tensor.autograd.impl.AddOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation;
import org.brain4j.math.tensor.autograd.impl.ConcatOperation;
import org.brain4j.math.tensor.autograd.impl.ConvolveOperation;
import org.brain4j.math.tensor.autograd.impl.DivOperation;
import org.brain4j.math.tensor.autograd.impl.GatherOperation;
import org.brain4j.math.tensor.autograd.impl.LayerNormOperation;
import org.brain4j.math.tensor.autograd.impl.MatMulOperation;
import org.brain4j.math.tensor.autograd.impl.MaxPoolOperation;
import org.brain4j.math.tensor.autograd.impl.MulOperation;
import org.brain4j.math.tensor.autograd.impl.ReshapeOperation;
import org.brain4j.math.tensor.autograd.impl.RMSNormOperation;
import org.brain4j.math.tensor.autograd.impl.SliceOperation;
import org.brain4j.math.tensor.autograd.impl.SqueezeOperation;
import org.brain4j.math.tensor.autograd.impl.SubOperation;
import org.brain4j.math.tensor.autograd.impl.TransposeOperation;

/**
 * A multidimensional array that supports vectorized operations.
 *
 * <p>The Tensor interface provides:
 * <ul>
 *   <li>Vectorized arithmetic operations (add, multiply, divide etc)
 *   <li>Matrix operations (matmul, transpose, etc)
 *   <li>Shape manipulation (reshape, squeeze, etc)
 *   <li>Automatic differentiation support
 *   <li>CPU and GPU backend compatibility
 * </ul>
 *
 * <p>Tensors can be created via factory methods in {@link org.brain4j.math.Tensors}:
 * <pre>{@code
 * // Create tensors
 * Tensor vector = Tensors.vector(1, 2, 3, 4);
 * Tensor matrix = Tensors.matrix(2, 2, new float[]{1,2,3,4});
 *
 * // Perform operations
 * Tensor result = matrix.matmul(vector);
 * }</pre>
 *
 * <p>The framework automatically handles moving tensors between CPU and GPU
 * as needed based on the operations being performed.
 *
 * Note: unless specified otherwise, all operations which return
 * a new tensor do not retain the autograd context from the input
 */
public interface Tensor extends Iterable<Float>, Copyable<Tensor> {

    /**
     * Returns the size of the specified dimension.
     *
     * @param index dimension index
     * @return size of the dimension
     * @throws IndexOutOfBoundsException if index >= rank()
     */
    int shapeAt(int index);

    /**
     * Returns the shape (dimensions) of this tensor.
     * <p>
     * For example, a 2x3 matrix would return [2, 3], while a
     * 3D tensor of size 2x3x4 would return [2, 3, 4].
     *
     * @return the tensor shape
     */
    Shape shape();

    /**
     * Returns the raw data buffer of this tensor.
     * <p>
     * The returned array contains the tensor elements in row-major order.
     * Note that for efficiency this may return the internal array - do not modify
     * the returned array unless you are certain that is safe.
     *
     * @return float array containing tensor data
     */
    float[] data();

    /**
     * Returns the stride (step size) for each dimension.
     * <p>
     * The stride array indicates how many elements to skip to move
     * to the next position in each dimension. For example, in a
     * 2x3 matrix stored in row-major order, the strides would be [3,1].
     *
     * @return array containing stride for each dimension
     */
    int[] strides();
    
    /**
     * Converts the tensor data to a byte array.
     * @return a byte array
     */
    byte[] toByteArray();

    /**
     * Gets the linear index of the specified indices in the tensor.
     * @param indices the multidimensional indices of the tensor
     * @return a linear index that represent the specified indices in 1 dimension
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
     * @return the current tensor modified
     */
    Tensor set(float value, int... indices);
    
    /**
     * Sets the value at the specified indices in the tensor.
     * @param value the value to set
     * @param indices the indices where the value should be set
     * @return the current tensor modified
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
     * @return the current tensor modified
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
     * @return the current tensor modified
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
     * @return the current tensor modified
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
     * @return the current tensor modified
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
     * @return the current tensor modified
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
     * @return a new tensor with the result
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
     * @return the current tensor modified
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
     * @return the current tensor modified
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

    default Tensor pow(double value) {
        return usesGrad() ? forward(new ScalarPowOperation(value)) : copy().powHere(value);
    }

    /**
     * Raises each element to a tensor exponent in place, without recording autograd.
     * @param other the tensor containing the exponents
     * @return this tensor
     */
    Tensor powHere(Tensor other);

    default Tensor pow(Tensor other) {
        if (usesGrad() || other.usesGrad()) {
            return forward(new TensorPowOperation(), other);
        }
        return copy().powHere(other);
    }

    /**
     * Takes the square root of each element of the tensor.
     * @return a new tensor with the result
     */
    Tensor sqrtHere();

    /** Returns the elementwise square root, recording autograd when needed. */
    default Tensor sqrt() {
        return pow(0.5);
    }

    /**
     * Flattens the tensor in a 1D vector.
     * @return a new tensor with shape: [elements]
     */
    Tensor flatten();

    /**
     * Computes the (batched) matrix product of this tensor by another.
     * <p>
     * Treats the last two dimensions of each tensor as matrices of shape
     * {@code [m × n]} and {@code [n × p]}. Any preceding dimensions are
     * treated as batch dimensions and must be broadcastable between the two
     * tensors according to broadcasting rules.
     * <p>
     * Formally, if this tensor has shape
     * {@code [..., m, n]} and {@code other} has shape {@code [..., n, p]}, then
     * the result will have shape {@code [..., m, p]}.
     * <p>
     * <strong>For example:</strong>
     * <blockquote><pre>
     *     // A has shape [2, 3], B has shape [3, 4]
     *     A.matmul(B)      // returns shape [2, 4]
     *
     *     // A has shape [5, 2, 3], B has shape [5, 3, 4]
     *     A.matmul(B)      // returns shape [5, 2, 4]
     *
     *     // A has shape [5, 1, 2, 3], B has shape [1, 6, 3, 4]
     *     A.matmul(B)      // returns shape [5, 6, 2, 4] (batch dims broadcasted)
     * </pre></blockquote>
     *
     * @param other the right-hand operand
     * @return a new tensor containing the matrix product, with shape {@code [..., m, p]}
     * @throws IllegalArgumentException if the two tensors’ shapes are not compatible for matrix multiplication
     * @see #transpose()
     */
    Tensor matmul(Tensor other);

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

    /** Returns last-axis normalization and records its gradient. */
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
     * Computes a lazy-transposition of this tensor.
     * This operation has complexity O(1) if the normal matrix multiplication
     * provider is used. When SIMD is enabled, this operation delegates to
     * a high-performance in place transposition.
     * @return a new transposed tensor.
     */
    Tensor transpose();
    
    /**
     * Computes a lazy-transposition of this tensor.
     * This operation has complexity O(1) if the normal matrix multiplication
     * provider is used. When SIMD is enabled, this operation delegates to
     * a high-performance in place transposition.
     * @param dim1 the first dimension to transpose
     * @param dim2 the second dimension to transpose
     * @return a new transposed tensor.
     */
    Tensor transpose(int dim1, int dim2);

    /**
     * Gets whether the current tensor is transposed.
     * @return true if the tensor is transposed, false otherwise
     */
    boolean transposed();
    /** Returns the sum of all elements as a differentiable scalar tensor. */
    default Tensor sum() {
        return flatten().sum(0, false);
    }

    /** Returns the mean of all elements as a differentiable scalar tensor. */
    default Tensor mean() {
        return sum().div(elements());
    }

    /** Returns the population variance as a differentiable scalar tensor. */
    default Tensor variance() {
        Tensor centered = sub(mean());
        return centered.mul(centered).mean();
    }

    /** Returns the global maximum as a differentiable scalar tensor. */
    default Tensor max() {
        var operation = new ExtremumOperation(true);
        return usesGrad() ? forward(operation) : operation.compute(this);
    }

    /** Returns the global minimum as a differentiable scalar tensor. */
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
     * The sign is defined as: -1 for negative values, 0 for zero, and 1 for positive values.
     *
     * @return a new tensor with the sign of each element
     */
    Tensor sign();

    /** Applies sign in place, without recording autograd. */
    Tensor signHere();

    /**
     * Reshapes the current tensor to a new shape.
     * @param newShape the new shape of the tensor
     * @return a copy of the tensor with a new shape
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
     * Concatenates this tensor with another tensor along the last dimension.
     * For this method to work, tensors must have shape <code>[..., a, b]</code> with the same <code>a</code>.
     * @param other the tensor to concatenate
     * @return a new concatenated tensor
     */
    Tensor concat(Tensor other, int dimension);

    /**
     * Activates all the elements of this tensor using the specified activation function.
     * @param activation the activation function
     * @return a new activated tensor
     */
    Tensor activate(Activation activation);

    /** Applies the activation in place, without recording autograd. */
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
     * Applies a given function to each element of the tensor and returns a new tensor with the results.
     * @param function the function to apply
     * @return the current tensor
     */
    Tensor mapHere(D2DFunction function);

    /** Maps to a new tensor. Supply a derivative when gradients are enabled. */
    default Tensor map(D2DFunction function) {
        if (usesGrad()) {
            throw new IllegalStateException("A derivative is required to map a tensor that tracks gradients");
        }
        return copy().mapHere(function);
    }

    /** Maps to a new tensor and records the supplied scalar derivative. */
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
     * Delegates to {@link #forward(Operation, Tensor)} using {@link LayerNormOperation}.
     * @param weight the scale tensor
     * @param bias the shift tensor
     * @param epsilon small constant avoiding division by zero
     * @return the resulting tensor from the operation
     */
    Tensor layerNorm(Tensor weight, Tensor bias, double epsilon);

    /** Applies weighted layer normalization in place. */
    Tensor layerNormHere(Tensor weight, Tensor bias, double epsilon);

    /**
     * Delegates to {@link #forward(Operation, Tensor)} using {@link RMSNormOperation}.
     * @param weight the scale tensor
     * @param epsilon small constant avoiding division by zero
     * @return the resulting tensor from the operation
     */
    Tensor rmsNorm(Tensor weight, double epsilon);

    /** Applies RMS normalization in place. */
    Tensor rmsNormHere(Tensor weight, double epsilon);

    /**
     * Delegates to {@link #forward(Operation, Tensor)} using {@link GatherOperation}.
     * @param table the embedding table to gather from
     * @return the resulting tensor from the operation
     */
    Tensor gather(Tensor table);

    /**
     * Delegates to {@link #forward(Operation, Tensor)} using {@link MaxPoolOperation}.
     * @param stride the stride to use on the pooling
     * @param windowHeight the window height of the pooling
     * @param windowWidth the window width of the pooling
     * @return the pooling result in a new tensor
     */
    Tensor maxPool(int stride, int windowHeight, int windowWidth);

    
    
    /**
     * Flips the tensor by 180 degrees.
     * @return a new flipped tensor
     */
    Tensor flip();

    /** Reverses all axes in place, without recording autograd. */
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

    /** Applies last-axis softmax in place, without recording autograd. */
    Tensor softmaxHere(double temperature);

    /** Applies softmax in place with temperature 1. */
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

    /** Applies relu in place without recording autograd. */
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

    /** Applies sigmoid in place without recording autograd. */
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

    /** Applies tanh in place without recording autograd. */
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
