package org.brain4j.math.data;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Supplier;

import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.operations.attention.CachedAttention;
import org.brain4j.math.tensor.Tensor;

/**
 * Holds tensors for a training pass, a prediction or one incremental generation.
 * Close a decoding cache after the last prediction to release its device buffers.
 */
public class StatesCache implements AutoCloseable {

    private final Map<Object, Tensor> tensorCache;
    private final Map<String, Tensor[]> states;
    private final Map<Object, Recurrent> recurrent;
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
        this.recurrent = capacity == 0 ? Map.of() : new IdentityHashMap<>();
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

    private record Recurrent(int batch, int next, Device device, Object value) {}

    /**
     * Gets or initializes mutable CPU state for a layer at the current decoding position.
     *
     * @param <S> type of the recurrent state
     * @param layer identity of this use of the layer in the model
     * @param type type used to cast a previously cached state
     * @param batch batch size, fixed for the session
     * @param rows number of new positions in the chunk
     * @param initial factory called on the first chunk for this layer
     * @return the mutable layer state owned by this cache
     * @throws IllegalStateException if decoding is inactive or the layer position is out of sync
     * @throws IllegalArgumentException if the chunk length, batch size or device is incompatible
     * @throws ClassCastException if the cached state has a different type
     */
    public <S> S recurrentState(Object layer, Class<S> type, int batch, int rows, Supplier<S> initial) {
        return recurrentState(layer, type, batch, rows, null, initial);
    }

    /**
     * Gets or initializes mutable state for a layer and records the chunk as consumed.
     * Call once per layer per chunk, then {@link #advance(int)} after all layers have run.
     * The cache closes states that implement {@link AutoCloseable} when decoding ends.
     *
     * @param <S> type of the recurrent state
     * @param layer identity of this use of the layer in the model
     * @param type type used to cast a previously cached state
     * @param batch batch size, fixed for the session
     * @param rows number of new positions in the chunk
     * @param device device associated with the state, or {@code null} for CPU
     * @param initial factory called on the first chunk for this layer
     * @return the mutable layer state owned by this cache
     * @throws IllegalStateException if decoding is inactive or the layer position is out of sync
     * @throws IllegalArgumentException if the chunk length, batch size or device is incompatible
     * @throws ClassCastException if the cached state has a different type
     */
    public <S> S recurrentState(Object layer, Class<S> type, int batch, int rows, Device device, Supplier<S> initial) {
        checkLength(rows);
        Recurrent saved = recurrent.get(layer);
        if (position != (saved == null ? 0 : saved.next)) {
            throw new IllegalStateException("Recurrent state is out of sync with decoding position " + position);
        }
        if (saved != null && batch != saved.batch) {
            throw new IllegalArgumentException("Batch size cannot change during decoding");
        }

        if (saved != null && saved.device != device) {
            throw new IllegalArgumentException("Device cannot change during decoding");
        }
        S state = saved == null ? initial.get() : type.cast(saved.value);
        recurrent.put(layer, new Recurrent(batch, position + rows, device, state));
        pendingRows = rows;
        return state;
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
     * Releases the per-layer attention and recurrent buffers after the last prediction.
     *
     * @throws IllegalStateException if any resource fails to close
     */
    @Override
    public void close() {
        if (closed || !isDecoding()) {
            return;
        }

        closed = true;
        List<AutoCloseable> resources = new ArrayList<>(attention.values());
        for (Recurrent state : recurrent.values()) {
            if (state.value instanceof AutoCloseable resource) {
                resources.add(resource);
            }
        }
        attention.clear();
        recurrent.clear();

        IllegalStateException failure = null;
        for (AutoCloseable resource : resources) {
            try {
                resource.close();
            } catch (Exception exception) {
                if (failure == null) {
                    failure = new IllegalStateException("Failed to close decoding state", exception);
                } else {
                    failure.addSuppressed(exception);
                }
            }
        }
        if (failure != null) {
            throw failure;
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
