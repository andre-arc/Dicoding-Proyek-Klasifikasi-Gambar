# ponytail: reuse the example's proven TF 2.19 stack; legacy Keras 2 so the
# save/convert idioms in the notebook match the known-good example verbatim.
FROM tensorflow/tensorflow:2.19.0

# Keras 3 is default in TF 2.19; force Keras 2 so tf.saved_model.save /
# from_keras_model / tfjs.save_keras_model behave like the reference project.
ENV TF_USE_LEGACY_KERAS=1

WORKDIR /work

RUN pip install --no-cache-dir \
    tensorflowjs==4.22.0 \
    tf-keras \
    split-folders==0.6.1 \
    kaggle==2.0.2 \
    seaborn==0.13.2 \
    scikit-learn==1.6.1 \
    Pillow==11.3.0 \
    h5py==3.16.0 \
    jupyter nbconvert nbformat ipykernel

# ponytail: tensorflowjs hard-imports tensorflow_decision_forests, whose wheel is
# built against protobuf 6 and clashes with TF 2.19's protobuf 5. We never use
# decision forests (Keras->TFJS doesn't need it), so replace TFDF with an empty
# stub module to satisfy the import. Upgrade path: drop this once tfjs/TFDF/TF
# ship a protobuf-aligned combo.
RUN pip uninstall -y tensorflow_decision_forests >/dev/null 2>&1 || true && \
    SP=$(python -c 'import site;print(site.getsitepackages()[0])') && \
    mkdir -p "$SP/tensorflow_decision_forests" && \
    echo '__version__="0.0.0-stub"' > "$SP/tensorflow_decision_forests/__init__.py"

# notebook + artifacts live in the mounted /work volume (submission/)
CMD ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", \
     "--ExecutePreprocessor.timeout=7200", "notebook.ipynb"]
