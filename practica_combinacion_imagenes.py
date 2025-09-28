# Combinación de imágenes con máscara

from PIL import Image
import numpy as np
import os

# Todos los Archivos de entrada que ocuparemos
FN_FONDO1 = "Fondo1.jpeg"       # Fondo estático 1
FN_FONDO2 = "Fondo2.jpeg"       # Fondo estático 2
FN_FONDO3 = "Fondo3.jpeg"       # Fondo estático 3
FN_ALUMNO = "Alumno.jpeg"       # Imagen del alumno
FN_FONDOFAMOSO = "FondoFamoso.jpeg"   # Fondo del lugar famoso
FN_RECTANGULO = "Rectangulo.jpg"      # Rectángulo difuminado (para el nombre)
FN_NOMBRE = "Nombre.png"              # Imagen con el nombre que pondremos

# Carpeta para guardar nuestros resultados
GUARDAR_DIR = "resultados_practica"

# Umbral para segmentación
# Si es None, se calcula automáticamente con Ótsu
# Pero podemos jugar con el y modificarlo como (30 0 40 o 20) (fijo)
UMBRAL_FIJO = None   

# Nuestras Funciones 

def abrir_rgb(fn):
    """Abrir una imagen y convertirla a RGB."""
    return Image.open(fn).convert("RGB")

def asegurar_tamano(img, size):
    """Redimensionar la imagen a un tamaño fijo."""
    return img.resize(size, Image.BILINEAR)

def to_np(img):
    """Convertir imagen PIL a arreglo NumPy (uint8)."""
    return np.asarray(img, dtype=np.uint8)

def to_img(arr):
    """Convertir arreglo NumPy a imagen PIL (RGB)."""
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")

def clip8(x):
    """Asegurar que los valores estén en rango [0,255]."""
    return np.minimum(255, np.maximum(0, x)).astype(np.uint8)

def diferencia_L1_por_pixel(a_rgb, m_rgb):
    """
    Calculamos la diferencia entre dos imágenes (alumno - fondo promedio).
    - Se toma la diferencia absoluta en cada canal.
    - Luego se la promediamos para obtener un solo valor por pixel.
    """
    diff = np.abs(a_rgb.astype(np.int16) - m_rgb.astype(np.int16))
    d = (diff[...,0] + diff[...,1] + diff[...,2]) // 3
    return d.astype(np.uint8)

def otsu_umbral(img_gris):
    """
    Calculamos el umbral automáticamente con el método de Ótsu.
    Que divide la imagen en objeto/fondo maximizando la varianza entre clases.
    """
    hist = np.bincount(img_gris.flatten(), minlength=256).astype(np.float64)
    total = img_gris.size
    prob = hist / total
    omega = np.cumsum(prob)                       # probabilidad acumulada
    mu = np.cumsum(prob * np.arange(256))         # media acumulada
    mu_t = mu[-1]                                 # media total
    denom = omega * (1.0 - omega)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma_b2 = ((mu_t * omega - mu) ** 2) / np.where(denom == 0, 1, denom)
    t = np.nanargmax(sigma_b2)                    # umbral óptimo
    return int(t)

def binarizar(img_gris, umbral):
    """Convertimos una imagen de grises en binaria (0 y 255) usando el umbral."""
    U = np.zeros_like(img_gris, dtype=np.uint8)
    U[img_gris > umbral] = 255
    return U

def aplicar_mascara_AND(img_rgb, mask_bin):
    """
    Aplicamos la máscara binaria a una imagen:
    - Si U=255 -> se conserva el pixel
    - Si U=0   -> se elimina (se pone en negro)
    """
    if mask_bin.ndim == 3:
        mask_bin = mask_bin[..., 0]
    m2 = (mask_bin == 255)
    out = np.zeros_like(img_rgb, dtype=np.uint8)
    out[m2] = img_rgb[m2]
    return out

def aplicar_NOT(mask_bin):
    """Invertimos una máscara binaria (0 ↔ 255)."""
    if mask_bin.ndim == 3:
        mask_bin = mask_bin[..., 0]
    inv = np.where(mask_bin == 0, 255, 0).astype(np.uint8)
    return inv

def composicion_dura(F_rgb, A_rgb, U_bin):
    """
    Realiza la composición dura:
    R = (F AND NOT U) OR (A AND U)
    - Donde si hay máscara, insertamos al alumno.
    - Donde no hay máscara, se deja el fondo famoso (valquirico).
    """
    notU = aplicar_NOT(U_bin)
    parteF = aplicar_mascara_AND(F_rgb, notU)   # Fondo donde no esta el alumno
    parteA = aplicar_mascara_AND(A_rgb, U_bin)  # Foto del Alumno donde sí hay máscara
    R = clip8(parteF.astype(np.int16) + parteA.astype(np.int16))
    return R

# 1 Cargamos las imágenes
# Y Verifica que existan todas las fotos que ocupamos
for fn in [FN_FONDO1, FN_FONDO2, FN_FONDO3, FN_ALUMNO, FN_FONDOFAMOSO, FN_RECTANGULO, FN_NOMBRE]:
    if not os.path.exists(fn):
        raise FileNotFoundError(f"No se encontró el archivo: {fn}")

# Cargamos las imágenes principales
A = abrir_rgb(FN_ALUMNO)
F1 = abrir_rgb(FN_FONDO1)
F2 = abrir_rgb(FN_FONDO2)
F3 = abrir_rgb(FN_FONDO3)
F  = abrir_rgb(FN_FONDOFAMOSO)
N_rect = Image.open(FN_RECTANGULO).convert("L")   # rectángulo en escala de grises
B = Image.open(FN_NOMBRE).convert("RGB")          # imagen con el nombre

# Ajustamos todas las imagenes al tamaño de la foto del alumno
W, H = A.size
F1 = asegurar_tamano(F1, (W,H))
F2 = asegurar_tamano(F2, (W,H))
F3 = asegurar_tamano(F3, (W,H))
F  = asegurar_tamano(F,  (W,H))
N_rect = asegurar_tamano(N_rect, (W,H))
B = asegurar_tamano(B, (W,H))

# 2  Modelo de fondo (sacamos el promedio o media)
# Promediamos pixel a pixel los tres fondos para obtener un fondo de referencia
F1a, F2a, F3a = to_np(F1), to_np(F2), to_np(F3)
M = ((F1a.astype(np.uint16) + F2a.astype(np.uint16) + F3a.astype(np.uint16)) // 3).astype(np.uint8)

# 3 Diferencia + Umbralización
Aa = to_np(A)                  # Alumno en arreglo NumPy
D = diferencia_L1_por_pixel(Aa, M)  # Diferencia con el fondo promedio

# Selección de umbral (automático o fijo)
if UMBRAL_FIJO is None:
    t = otsu_umbral(D)
else:
    t = int(UMBRAL_FIJO)

U = binarizar(D, t)             # Máscara binaria (0 = todo el fondo, 255 = alumno)

# 4 Composición dura
Fa = to_np(F)                   # Fondo famoso en NumPy
R = composicion_dura(Fa, Aa, U) # Resultado de insertar al alumno en el fondo

# 5 Nombre con rectángulo difuminado
Ba = to_np(B)                   # Imagen del nombre
Na = np.asarray(N_rect, dtype=np.uint8)       # Rectángulo en escala de grises
Na3 = np.repeat(Na[...,None], 3, axis=2)      # Expandir a 3 canales

# Mezclamos: suaviza el rectángulo con el nombre sobre el resultado R
G = ((R.astype(np.uint16) * (255 - Na3).astype(np.uint16) +
      Ba.astype(np.uint16) * Na3.astype(np.uint16)) // 255).astype(np.uint8)

# 6 Por ultimo guardamos resultados
os.makedirs(GUARDAR_DIR, exist_ok=True)

to_img(M).save(os.path.join(GUARDAR_DIR, "01_modelo_M_media.jpg"))      # Fondo promedio
Image.fromarray(D).save(os.path.join(GUARDAR_DIR, "02_diferencia_D.jpg")) # Diferencia
Image.fromarray(U).save(os.path.join(GUARDAR_DIR, "03_mascara_U_binaria.png")) # Máscara binaria
to_img(R).save(os.path.join(GUARDAR_DIR, "04_composicion_dura_R.jpg"))  # Alumno insertado
B.save(os.path.join(GUARDAR_DIR, "05_B_nombre.png"))                    # Nombre original
N_rect.convert("RGB").save(os.path.join(GUARDAR_DIR, "06_N_rectangulo.jpg")) # Rectángulo
to_img(G).save(os.path.join(GUARDAR_DIR, "07_Resultado_final_G.jpg"))             # Resultado final

print("ya quedo. Todo shido :", GUARDAR_DIR)
print(f"Umbral usado para U: {t}")
