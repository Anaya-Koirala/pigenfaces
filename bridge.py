import shutil
import numpy as np
import eigenfaces as ef

DATASET_PATH = "/dataset"
trainingImages: list[ef.TrainingImage] = []
model: ef.EigenfaceModel | None = None


def clear_dataset():
    shutil.rmtree(DATASET_PATH, ignore_errors=True)


def to_pixels(vec: np.ndarray, img_size: int) -> bytes:
    return np.asarray(ef.vec_to_img(vec, img_size), dtype=np.uint8).tobytes()


def run_train(num_eigenfaces: int, img_size: int) -> dict:
    global trainingImages, model

    try:
        trainingImages, model = ef.train(DATASET_PATH, num_eigenfaces, img_size)
    except ValueError as error:
        return {"error": str(error)}

    eigenfaces: list[bytes] = []
    for l in range(model.eigenfaces_u.shape[1]):
        eigenfaces.append(to_pixels(model.eigenfaces_u.T[l], img_size))

    return {
        "count": len(trainingImages),
        "img_size": img_size,
        "meanFace": to_pixels(model.meanface_Psi, img_size),
        "eigenfaces": eigenfaces,
    }


def run_classify(path: str) -> dict:
    if model is None:
        return {"error": "Train before classifying"}

    try:
        img_vec_Gamma = ef.load_image(path, model.img_size)
    except ValueError as error:
        return {"error": str(error)}

    closestImage, distance_epsilon = ef.classify(img_vec_Gamma, trainingImages, model)
    isFace, faceSpaceDistance_epsilon = ef.is_face(img_vec_Gamma, model)

    return {
        "img_size": model.img_size,
        "input": to_pixels(img_vec_Gamma, model.img_size),
        "match": to_pixels(closestImage.img_vec_Gamma, model.img_size),
        "label": closestImage.label,
        "distance": float(distance_epsilon),
        "isFace": bool(isFace),
        "faceSpaceDistance": float(faceSpaceDistance_epsilon),
        "maxFaceSpaceDistance": float(model.max_face_space_distance_epsilon),
    }
