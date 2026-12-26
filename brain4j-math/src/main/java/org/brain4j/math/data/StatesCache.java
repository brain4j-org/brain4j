package org.brain4j.math.data;

import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Map;

import org.brain4j.math.operations.attention.CachedAttention;
import org.brain4j.math.tensor.Tensor;

/**
 * Holds tensors for a training pass, a prediction or one incremental generation.
 * Close a decoding cache after the last prediction to release its device buffers.
 */
public class StatesCache implements AutoCloseable {

    private final Map<Object, Tensor> tensorCache;
    private final Map<String, Tensor[]> states;
    private final boolean training;
    private final int capacity;
    private final Map<Object, CachedAttention> attention;
    private int position;
    private int pendingRows;
    private boolean closed;

    /**
     * Creates an inference session for a prompt followed by new token chunks.
     *
     * @param capacity maximum number of input positions including the prompt
     * @return an empty generation cache
     * @throws IllegalArgumentException if the capacity is not positive
     */
    public static StatesCache forDecoding(int capacity) {
        if (capacity < 1) {
            throw new IllegalArgumentException("Decoding capacity must be positive");
        }

        return new StatesCache(false, capacity);
    }

    /**
     * Creates a cache for a training pass.
     *
     * @return a training-enabled cache
     */
    public static StatesCache withTraining() {
        return new StatesCache(true);
    }

    /**
     * Creates an inference cache.
     */
    public StatesCache() {
        this(false);
    }

    /**
     * Creates a cache for training or inference.
     */
    public StatesCache(boolean training) {
        this(training, 0);
    }

    private StatesCache(boolean training, int capacity) {
        this.training = training;
        this.capacity = capacity;
        this.attention = capacity == 0 ? Map.of() : new IdentityHashMap<>();
        this.states = new HashMap<>();
        this.tensorCache = new HashMap<>();
    }

    /**
     * Checks for incremental inference.
     *
     * @return whether each prediction supplies only new input positions
     */
    public boolean isDecoding() {
        return capacity > 0;
    }

    /**
     * Returns the position used by all layers in the current prediction.
     *
     * @return the absolute offset of the next input chunk, or zero for full predictions
     */
    public int position() {
        return position;
    }

    /**
     * Advances the shared offset once all layers have processed a chunk.
     *
     * @throws IllegalArgumentException if the length differs from the current chunk or exceeds the remaining capacity
     */
    public void advance(int length) {
        checkLength(length);
        position += length;
        pendingRows = 0;
    }

    /**
     * Evaluates a layer's new queries against its own cached keys and values.
     *
     * @param layer identity of the attention layer
     * @param qkv combined query, key and value projections
     * @return the context for the new positions
     */
    public Tensor attend(Object layer, Tensor qkv, int heads) {
        if (qkv.rank() != 3 || heads < 1) {
            throw new IllegalArgumentException("Expected rank-three projections and a positive head count");
        }

        int rows = qkv.shapeAt(1);
        checkLength(rows);
        CachedAttention kernel = attention.computeIfAbsent(layer, _ -> CachedAttention.create(qkv, heads, capacity));

        if (kernel.heads() != heads) {
            throw new IllegalArgumentException("The number of heads cannot change during decoding");
        }

        Tensor context = kernel.forward(qkv, position);
        pendingRows = rows;
        return context;
    }

    private void checkLength(int length) {
        if (closed || !isDecoding()) {
            throw new IllegalStateException("An active decoding session is required");
        }

        if (length <= 0 || length > capacity - position || (pendingRows != 0 && length != pendingRows)) {
            throw new IllegalArgumentException("Invalid chunk length " + length + " at position " + position);
        }
    }

    /**
     * Releases the per-layer attention buffers after the last prediction.
     */
    @Override
    public void close() {
        if (!closed && isDecoding()) {
            closed = true;
            attention.values().forEach(CachedAttention::close);
            attention.clear();
        }
    }

    /**
     * Checks whether this cache backs a training pass.
     *
     * @return true for training, false for inference
     */
    public boolean isTraining() {
        return training;
    }

    /**
     * Returns the cached tensor for the given key.
     *
     * @return the cached tensor, or {@code null} if absent
     */
    public Tensor get(Object key) {
        return tensorCache.get(key);
    }

    /**
     * Stores a tensor under the given key.
     */
    public void set(Object key, Tensor value) {
        tensorCache.put(key, value);
    }

    /**
     * Returns the stored states for the given key and id.
     *
     * @return the stored tensors, or {@code null} if absent
     */
    public Tensor[] getStates(Object key, String id) {
        return states.get(key.hashCode() + id);
    }

    /**
     * Stores states for the given key and id.
     */
    public void setStates(Object key, String id, Tensor... values) {
        states.put(key.hashCode() + id, values);
    }
}
