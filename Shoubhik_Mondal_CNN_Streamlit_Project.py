"""
Minor Project: CNN Image Classification and Streamlit Application
Student: Shoubhik Mondal
Batch: AI November batch

Install libraries:
    python -m pip install tensorflow matplotlib numpy streamlit

Run Part A (CNN):
    python Shoubhik_Mondal_CNN_Streamlit_Project.py --cnn

Run Part B (Streamlit):
    python -m streamlit run Shoubhik_Mondal_CNN_Streamlit_Project.py
"""

import sys


# ---------------- PART A: MNIST CNN CLASSIFICATION ----------------

def run_cnn():
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import tensorflow as tf
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Set a seed so that the experiment is easier to reproduce.
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    # Create a folder for the graphs and results.
    output = "cnn_results"
    os.makedirs(output, exist_ok=True)

    # 1. Load the MNIST dataset.
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    print("Training images:", x_train.shape)
    print("Testing images:", x_test.shape)
    print("Classes:", np.unique(y_train))

    # Display some examples from the training data.
    fig, axes = plt.subplots(2, 5, figsize=(8, 4.3))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x_train[i], cmap="gray")
        ax.set_title("Label: " + str(y_train[i]))
        ax.axis("off")
    fig.subplots_adjust(top=0.89, bottom=0.04, hspace=0.48, wspace=0.15)
    fig.savefig(os.path.join(output, "sample_images.png"), dpi=150)
    plt.close(fig)

    # 2. Convert pixel values from 0-255 to 0-1 and add a channel dimension.
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # Keep 5,000 training images aside for validation.
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_train, y_train = x_train[:-5000], y_train[:-5000]

    # 3. Create a small CNN using Keras.
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(8, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(16, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    model.summary()
    # Save the model summary for the report.
    with open(os.path.join(output, "model_summary.txt"), "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))

    # 4. Train the model.
    history = model.fit(x_train, y_train, epochs=5, batch_size=128,
                        validation_data=(x_val, y_val), verbose=2)

    # 5. Plot training and validation accuracy and loss.
    epochs = range(1, len(history.history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(epochs, history.history[metric], marker="o", label="Training")
        ax.plot(epochs, history.history["val_" + metric], marker="o",
                label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_xticks(list(epochs))
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(output, "training_graphs.png"), dpi=150)
    plt.close(fig)

    # 6. Evaluate the model on unseen test images.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print("Test loss:", round(test_loss, 4))
    print("Test accuracy:", round(test_accuracy * 100, 2), "%")

    # Choose five correct and five incorrect predictions if available.
    predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)
    correct = np.where(predictions == y_test)[0]
    wrong = np.where(predictions != y_test)[0]
    print("Correct predictions:", len(correct))
    print("Incorrect predictions:", len(wrong))
    indices = list(correct[:5]) + list(wrong[:5])

    fig, axes = plt.subplots(2, 5, figsize=(10, 5.3))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, indices):
        ax.imshow(x_test[i].reshape(28, 28), cmap="gray")
        color = "green" if predictions[i] == y_test[i] else "red"
        ax.set_title(f"Actual: {y_test[i]}\nPredicted: {predictions[i]}",
                     color=color, fontsize=12)
    fig.subplots_adjust(top=0.86, bottom=0.04, hspace=0.55, wspace=0.15)
    fig.savefig(os.path.join(output, "predictions.png"), dpi=150)
    plt.close(fig)

    # Write the measured results so the report can be updated after another run.
    with open(os.path.join(output, "results.txt"), "w", encoding="utf-8") as f:
        for epoch in epochs:
            i = epoch - 1
            f.write(f"Epoch {epoch}: train_accuracy={history.history['accuracy'][i]:.6f}, "
                    f"val_accuracy={history.history['val_accuracy'][i]:.6f}, "
                    f"train_loss={history.history['loss'][i]:.6f}, "
                    f"val_loss={history.history['val_loss'][i]:.6f}\n")
        f.write(f"Test accuracy: {test_accuracy:.6f}\nTest loss: {test_loss:.6f}\n")
        f.write(f"Correct: {len(correct)}\nIncorrect: {len(wrong)}\n")

    print("Graphs and results saved in:", output)


# ---------------- PART B: STUDENT MARKS CALCULATOR ----------------

def calculate_result(marks):
    # Marks must be entered for every subject and be between 0 and 100.
    if len(marks) != 5 or any(m is None or m < 0 or m > 100 for m in marks):
        raise ValueError("Please enter marks between 0 and 100 for all five subjects.")

    total = sum(marks)
    percentage = total / 5

    if any(m < 35 for m in marks):
        grade = "F"
        status = "Fail"
    else:
        status = "Pass"
        if percentage >= 90:
            grade = "A+"
        elif percentage >= 80:
            grade = "A"
        elif percentage >= 70:
            grade = "B"
        elif percentage >= 60:
            grade = "C"
        else:
            grade = "D"

    return total, percentage, grade, status


def run_app():
    import streamlit as st

    st.set_page_config(page_title="Student Marks Calculator", page_icon="📘")
    st.title("Student Marks Calculator")
    st.write("Enter marks out of 100 for each subject and click Calculate Result.")

    subjects = ["English", "Mathematics", "Computer Science", "Physics", "Chemistry"]

    with st.form("marks_form"):
        marks = []
        left, right = st.columns(2)
        for i, subject in enumerate(subjects):
            with left if i % 2 == 0 else right:
                marks.append(st.number_input(subject, min_value=0, max_value=100,
                                             value=None, step=1))
        calculate = st.form_submit_button("Calculate Result", type="primary")

    if calculate:
        try:
            total, percentage, grade, status = calculate_result(marks)
            if status == "Pass":
                st.success("Result: PASS")
            else:
                st.error("Result: FAIL (at least one subject is below 35)")
            c1, c2, c3 = st.columns(3)
            c1.metric("Total marks", f"{total}/500")
            c2.metric("Percentage", f"{percentage:.2f}%")
            c3.metric("Grade", grade)
        except ValueError as error:
            st.warning(str(error))

    st.caption("Grading rule: pass at 35 or above in every subject. "
               "A+: 90+, A: 80-89.99, B: 70-79.99, C: 60-69.99, D: below 60 if passed.")


if __name__ == "__main__":
    if "--cnn" in sys.argv:
        run_cnn()
    else:
        run_app()
