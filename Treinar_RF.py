import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# --- 1. CONFIGURAÇÃO ---
caminho_modelo = "Modelos/modelo_rf_queimadas.joblib"

# --- 2. DADOS DE TREINAMENTO --
DADOS_TREINAMENTO = {
    os.path.normpath(r"Img\image.png"): {
        'vegetacao': [(48, 141), (135, 74), (217, 273), (57, 256), (322, 306)],
        'queimada': [(867, 249), (717, 437), (686, 262), (865, 292), (522,525)],
        'fundo': []
    },
    os.path.normpath(r"Img\image2.png"): {
        'vegetacao': [(389, 181), (599, 90), (587, 253), (517, 20), (164, 339), (105, 27)],
        'queimada': [(45, 349), (104, 152), (48, 91), (264, 208), (122, 162)],
        'fundo': []
    },
    os.path.normpath(r"Img\image3.png"): {
        'vegetacao': [(618, 107), (888, 500), (762, 191), (805, 201), (842, 310)],
        'queimada': [(255, 370), (70, 375), (238, 241), (510, 365), (256, 486)],
        'fundo': [(285, 306), (256, 309), (72, 62)] #Fumaça
    },
    os.path.normpath(r"Img\image4.png"): {
        'vegetacao': [(96, 78), (31, 197), (182, 248), (291, 34), (34, 357)],
        'queimada': [(381, 24), (334, 133), (544, 219), (340, 325), (286, 199)],
        'fundo': []
    },
    os.path.normpath(r"Img\image5.png"): {
        'vegetacao': [(127, 41), (357, 36), (18, 190), (335, 201), (559, 144)],
        'queimada': [(409, 377), (115, 298), (414, 381), (180, 235), (649, 296)],
        'fundo': []
    },
    os.path.normpath(r"Img\img.png"): {
        'vegetacao': [],
        'queimada': [(294, 460), (606, 359), (136, 533), (129, 543), (83, 403), (146, 245), (572, 247), (624, 327), (140, 246), (273, 215)],
        'fundo': [(1, 0), (2, 0), (3, 0), (819, 92), (909, 68), (734, 159), (589, 137), (203, 114), (693,94)]
    },
    os.path.normpath(r"Img\img4.png"): {
        'vegetacao': [(160, 861), (259, 914), (309, 824), (494, 849), (871, 928), (1398, 967), (1072, 999), (1086, 308), (402, 492), (588, 280), (72, 116), (447, 53), (157, 367), (237,357)],
        'queimada': [],
        'fundo': []
    },
    os.path.normpath(r"Img\img5.png"): {
        'vegetacao': [(57, 371), (168, 367), (292, 379), (435, 416), (41, 269), (201, 169), (305, 206), (342, 228), (431, 241), (664, 149), (694, 164), (689, 211)],
        'queimada': [],
        'fundo': []
    }
}

# --- 3. FUNÇÕES AUXILIARES ---
def calcular_features(imagem_original):
    """
    Calcula as 7 features (R, G, B, H, S, V, ExG) para todos os pixels da imagem.
    Retorna um DataFrame com shape (H*W, 7).
    """
    imagem_float = imagem_original.astype(np.float32)
    B, G, R = cv2.split(imagem_float)

    # ExG (Excess Green Index)
    ExG = 2.0 * G - R - B

    # Conversão para HSV (cv2.cvtColor requer uint8 ou float normalizado)
    hsv = cv2.cvtColor(imagem_original, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv.astype(np.float32))

    # Cria um DataFrame de Features
    features = pd.DataFrame({
        'R': R.flatten(), 'G': G.flatten(), 'B': B.flatten(),
        'H': H.flatten(), 'S': S.flatten(), 'V': V.flatten(),
        'ExG': ExG.flatten()
    })

    return features


def extrair_amostras_de_imagem(caminho_imagem, amostras):
    """
    Carrega uma imagem e extrai as features e rótulos das amostras fornecidas.
    Retorna X (numpy array shape (n_samples, 7)) e y (shape (n_samples,)).
    """
    if not os.path.isfile(caminho_imagem):
        print(f"⚠️ Aviso: Imagem não encontrada em '{caminho_imagem}'. Pulando esta imagem.")
        return np.array([]), np.array([])

    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        print(f"⚠️ Aviso: Falha ao carregar a imagem '{caminho_imagem}'. Pulando.")
        return np.array([]), np.array([])

    H, W = imagem.shape[:2]

    X = [] # Features
    y = [] # Rótulos (Classes)

    # 1. Extrai features de todos os pixels da imagem
    features_df = calcular_features(imagem)

    # 2. Função para obter o índice de um pixel no DataFrame
    def get_pixel_index(x, y_coord):
        # Verifica se a coordenada está dentro dos limites da imagem
        if 0 <= x < W and 0 <= y_coord < H:
            return y_coord * W + x
        return -1

    # 3. Coleta amostras de Vegetação (Classe 1)
    for x, y_coord in amostras.get('vegetacao', []):
        idx = get_pixel_index(x, y_coord)
        if idx != -1:
            X.append(features_df.iloc[idx].values)
            y.append(1)
        else:
            print(f"   - Coordenada vegetacao {(x,y_coord)} fora dos limites ({W}x{H}).")

    # 4. Coleta amostras de Queimada (Classe 2)
    for x, y_coord in amostras.get('queimada', []):
        idx = get_pixel_index(x, y_coord)
        if idx != -1:
            X.append(features_df.iloc[idx].values)
            y.append(2)
        else:
            print(f"   - Coordenada queimada {(x,y_coord)} fora dos limites ({W}x{H}).")

    # 5. Coleta amostras de Variações De Queimada (Classe 0)
    for x, y_coord in amostras.get('fundo', []):
        idx = get_pixel_index(x, y_coord)
        if idx != -1:
            X.append(features_df.iloc[idx].values)
            y.append(0)
        else:
            print(f"   - Coordenada fundo {(x,y_coord)} fora dos limites ({W}x{H}).")

    return np.array(X), np.array(y)


# --- 4. PROCESSO DE TREINAMENTO ---
def treinar_modelo_multi_imagem():
    """
    Itera sobre o dicionário DADOS_TREINAMENTO, consolida todas as amostras
    e treina o Random Forest.
    """
    print("Iniciando treinamento do Random Forest com MÚLTIPLAS IMAGENS...")

    X_total = [] # Features totais
    y_total = [] # Rótulos totais
    total_amostras = 0

    imagens_faltando = []

    for caminho_imagem, amostras in DADOS_TREINAMENTO.items():
        caminho_imagem = os.path.normpath(caminho_imagem)
        print(f"-> Processando amostras da imagem: {caminho_imagem}")
        X_img, y_img = extrair_amostras_de_imagem(caminho_imagem, amostras)

        if len(X_img) > 0:
            X_total.append(X_img)
            y_total.append(y_img)
            total_amostras += len(X_img)
        else:
            imagens_faltando.append(caminho_imagem)

    if total_amostras == 0:
        print("❌ Erro: Nenhuma amostra válida foi extraída de nenhuma imagem. Verifique os caminhos e coordenadas.")
        if imagens_faltando:
            print("Imagens não encontradas ou sem amostras válidas:")
            for p in imagens_faltando:
                print(f" - {p}")
        return

    # Consolida todos os dados em um único dataset
    X_train = np.concatenate(X_total, axis=0)
    y_train = np.concatenate(y_total, axis=0)

    print(f"✅ Amostras totais coletadas para treinamento: {len(X_train)} pixels.")

    # Para inspeção: salvar as amostras coletadas (opcional)
    try:
        df_samples = pd.DataFrame(X_train, columns=['R','G','B','H','S','V','ExG'])
        df_samples['label'] = y_train
        os.makedirs('Modelos', exist_ok=True)
        df_samples.to_csv('Modelos/amostras_treinamento.csv', index=False)
        print("✅ Amostras salvas em 'Modelos/amostras_treinamento.csv'")
    except Exception as e:
        print(f"⚠️ Não foi possível salvar amostras: {e}")

    # Inicializa o classificador Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)

    # Treina o modelo
    try:
        rf_model.fit(X_train, y_train)
    except Exception as e:
        print(f"❌ Erro durante o treinamento: {e}")
        return

    # Salva o modelo treinado
    try:
        joblib.dump(rf_model, caminho_modelo, compress=3)
        print(f"✅ Treinamento concluído! Modelo salvo em '{caminho_modelo}'.")
    except Exception as e:
        print(f"❌ Erro ao salvar o modelo: {e}")


if __name__ == "__main__":
    treinar_modelo_multi_imagem()
