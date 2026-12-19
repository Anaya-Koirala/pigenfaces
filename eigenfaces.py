import numpy as np
from PIL import Image, ImageOps
import glob
import os
from dataclasses import dataclass

IMG_FORMATS = [".pgm", ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"]


@dataclass
class TrainingImage:
    label: str
    path: str
    img_vec_Gamma: np.ndarray
    weights_Omega: np.ndarray


@dataclass
class EigenfaceModel:
    img_size: int
    meanface_Psi: np.ndarray
    eigenfaces_u: np.ndarray
    max_face_space_distance_epsilon: float


def load_image(f: str, img_size: int) -> np.ndarray:
    try:
        image = Image.open(f)
        image = ImageOps.exif_transpose(image)
        image = ImageOps.grayscale(image)
        image = image.resize((img_size, img_size), Image.LANCZOS)  # ty: ignore[missing-attribute]
    except OSError:
        raise ValueError(f"Could not read image {f}")

    return np.asarray(image, dtype=np.float64).flatten() / 255.0


def find_images(path: str) -> list[str]:
    files: list[str] = []

    for f in glob.glob(os.path.join(path, "**", "*"), recursive=True):
        if os.path.splitext(f)[1].lower() in IMG_FORMATS:
            files.append(f)

    return files


def load_training_images(path: str, img_size: int) -> list[TrainingImage]:
    files = find_images(path)
    trainingImages: list[TrainingImage] = []

    for f in files:
        trainingImages.append(TrainingImage(
                        label=os.path.splitext(os.path.relpath(f, path))[0],
                        path=f,
                        img_vec_Gamma=load_image(f, img_size),
                        weights_Omega=np.array([])))

    return trainingImages


def get_mean_face(trainingImages: list[TrainingImage]) -> np.ndarray:
    imageVectors_Gamma: list[np.ndarray] = []

    for trainingImage in trainingImages:
        imageVectors_Gamma.append(trainingImage.img_vec_Gamma)

    return np.mean(imageVectors_Gamma, axis=0)


def get_image_matrix(trainingImages: list[TrainingImage], meanface_Psi: np.ndarray) -> np.ndarray:
    differenceFaces_Phi: list[np.ndarray] = []

    for trainingImage in trainingImages:
        differenceFaces_Phi.append(trainingImage.img_vec_Gamma - meanface_Psi)

    return np.column_stack(differenceFaces_Phi)


def get_eigenfaces(imageMatrix_A: np.ndarray, num_eigenfaces: int) -> np.ndarray:
    reducedMatrix_L = imageMatrix_A.T @ imageMatrix_A
    eigenvalues_mu, eigenvectors_v = np.linalg.eigh(reducedMatrix_L)
    eigenvalues_mu = np.flip(eigenvalues_mu)
    eigenvectors_v = np.fliplr(eigenvectors_v)

    eigenfaces_u: list[np.ndarray] = []
    for l in range(num_eigenfaces):
        if eigenvalues_mu[l] <= 1e-10 * eigenvalues_mu[0]:
            raise ValueError(f"These images only give {l} usable eigenfaces, lower M' or add more varied images")
        eigenface_u_l = imageMatrix_A @ eigenvectors_v.T[l]
        eigenfaces_u.append(eigenface_u_l / np.sqrt(eigenvalues_mu[l]))

    return np.column_stack(eigenfaces_u)


def get_weights(img_vec_Gamma, meanface_Psi, eigenfaces_u) -> np.ndarray:
    weightVector_Omega: list[float] = []

    for eigenface_u_k in eigenfaces_u.T:
        weight_omega_k = eigenface_u_k @ (img_vec_Gamma - meanface_Psi)
        weightVector_Omega.append(weight_omega_k)

    return np.array(weightVector_Omega)


def set_weights(trainingImages, meanface_Psi, eigenfaces_u):
    for trainingImage in trainingImages:
        trainingImage.weights_Omega = get_weights(trainingImage.img_vec_Gamma, meanface_Psi, eigenfaces_u)


def get_face_space_distance(img_vec_Gamma, meanface_Psi, eigenfaces_u) -> float:
    differenceFace_Phi = img_vec_Gamma - meanface_Psi
    weightVector_Omega = get_weights(img_vec_Gamma, meanface_Psi, eigenfaces_u)
    projection_Phi_f = np.zeros_like(differenceFace_Phi)

    for weight_omega_i, eigenface_u_i in zip(weightVector_Omega, eigenfaces_u.T):
        projection_Phi_f += weight_omega_i * eigenface_u_i

    return np.linalg.norm(differenceFace_Phi - projection_Phi_f)


def get_max_face_space_distance(trainingImages, meanface_Psi, eigenfaces_u) -> float:
    max_face_space_distance_epsilon = 0.0

    for trainingImage in trainingImages:
        faceSpaceDistance_epsilon = get_face_space_distance(trainingImage.img_vec_Gamma, meanface_Psi, eigenfaces_u)
        max_face_space_distance_epsilon = max(max_face_space_distance_epsilon, faceSpaceDistance_epsilon)

    return max_face_space_distance_epsilon


def train(path, num_eigenfaces, img_size) -> tuple[list[TrainingImage], EigenfaceModel]:
    if img_size < 1:
        raise ValueError("N must be at least 1")

    trainingImages = load_training_images(path, img_size)
    numImages_M = len(trainingImages)

    if numImages_M < 2:
        raise ValueError("Need at least 2 images in that folder")

    maxEigenfaces = min(img_size**2, numImages_M - 1)
    if num_eigenfaces < 1 or num_eigenfaces > maxEigenfaces:
        raise ValueError(f"M' must be between 1 and {maxEigenfaces} (at most N^2 = {img_size**2} pixels and M - 1 = {numImages_M - 1} images)")

    meanface_Psi = get_mean_face(trainingImages)
    imageMatrix_A = get_image_matrix(trainingImages, meanface_Psi)
    eigenfaces_u = get_eigenfaces(imageMatrix_A, num_eigenfaces)
    set_weights(trainingImages, meanface_Psi, eigenfaces_u)
    max_face_space_distance_epsilon = get_max_face_space_distance(trainingImages, meanface_Psi, eigenfaces_u)

    return trainingImages, EigenfaceModel(img_size, meanface_Psi, eigenfaces_u, max_face_space_distance_epsilon)


def classify(img_vec_Gamma, trainingImages, model: EigenfaceModel) -> tuple[TrainingImage, float]:
    weightVector_Omega = get_weights(img_vec_Gamma, model.meanface_Psi, model.eigenfaces_u)
    closestImage = trainingImages[0]
    closestDistance_epsilon = np.inf

    for trainingImage in trainingImages:
        distance_epsilon = np.linalg.norm(weightVector_Omega - trainingImage.weights_Omega)
        if distance_epsilon < closestDistance_epsilon:
            closestImage = trainingImage
            closestDistance_epsilon = distance_epsilon

    return closestImage, closestDistance_epsilon


def is_face(img_vec_Gamma, model: EigenfaceModel) -> tuple[bool, float]:
    faceSpaceDistance_epsilon = get_face_space_distance(img_vec_Gamma, model.meanface_Psi, model.eigenfaces_u)
    return (faceSpaceDistance_epsilon <= model.max_face_space_distance_epsilon, faceSpaceDistance_epsilon)


def vec_to_img(vec, img_size) -> Image.Image:
    mat = vec.reshape(img_size, img_size)
    valueRange = mat.max() - mat.min()

    if valueRange == 0:
        mat = np.zeros_like(mat)
    else:
        mat = (mat - mat.min()) / valueRange * 255.0

    return Image.fromarray(mat.astype(np.uint8))
