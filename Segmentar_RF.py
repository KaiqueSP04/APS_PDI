import cv2
import numpy as np
import pandas as pd
import joblib
import os
import sys

# --- 1. CONFIGURAÇÃO ---
Imagem = r"tst/tst5.png"
caminho_modelo = "Modelos/modelo_rf_queimadas.joblib"

# --- 2. FUNÇÕES AUXILIARES (Reutilizadas de Treinar_RF.py) ---
def calcular_features(imagem_original):

    imagem_float = imagem_original.astype(np.float32)
    B, G, R = cv2.split(imagem_float)
    ExG = 2.0 * G - R - B
    hsv = cv2.cvtColor(imagem_original, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    features = pd.DataFrame({
        'R': R.flatten(), 'G': G.flatten(), 'B': B.flatten(),
        'H': H.flatten(), 'S': S.flatten(), 'V': V.flatten(),
        'ExG': ExG.flatten()
    })
    return features

# --- 3. PROCESSO DE SEGMENTAÇÃO ---
def segmentar_imagem(caminho_imagem):
    print(f"Iniciando segmentação de: {caminho_imagem}")
    
    # Carrega a imagem
    imagem = cv2.imread(caminho_imagem)
    if imagem is None:
        print(f"Erro: Imagem não encontrada em '{caminho_imagem}'. Verifique o caminho.")
        return

    # Carrega o modelo treinado
    if not os.path.exists(caminho_modelo):
        print(f"Erro: Modelo não encontrado em '{caminho_modelo}'. Execute o Treinar_RF.py primeiro.")
        return
        
    rf_model = joblib.load(caminho_modelo)
    print("✅ Modelo Random Forest carregado com sucesso.")

    # Extrai features de TODOS os pixels da imagem
    H, W, _ = imagem.shape
    X_pred = calcular_features(imagem)
    
    # Faz a predição para todos os pixels
    print("Fazendo predição...")
    y_pred = rf_model.predict(X_pred)
    
    # Remodela o array de predições para o formato da imagem (H x W)
    mask_pred = y_pred.reshape(H, W).astype(np.uint8)

    # --- 4. VISUALIZAÇÃO ---
    
    # Cria a imagem colorida de resultado
    resultado = np.zeros_like(imagem)
    
    # Classes: 1=Vegetação (Verde), 2=Queimada (Laranja), 0=Fundo (Preto)
    resultado[mask_pred == 1] = [0, 255, 0]     # Vegetação (verde)
    resultado[mask_pred == 2] = [0, 140, 255]    # Queimadas (laranja)
    resultado[mask_pred == 0] = [0, 180, 255]    # Variação De Queimada (Amarelado)

    # Exibição
    cv2.imshow('Original', imagem)
    cv2.imshow('Segmentacao com Random Forest (IA)', resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    print("✅ Segmentação concluída. Janelas de visualização abertas.")

if __name__ == "__main__":
    # Verifica se o usuário passou o caminho da imagem como argumento
    if len(sys.argv) < 2:
        print("Uso: python Segmentar_RF.py <caminho_da_imagem>")
        print("Exemplo: python Segmentar_RF.py Img/nova_imagem.jpg")
        # Se não passar, usa o caminho padrão para compatibilidade
        caminho_padrao = Imagem
        print(f"Usando caminho padrão: {caminho_padrao}")
        segmentar_imagem(caminho_padrao)
    else:
        # Usa o caminho fornecido pelo usuário
        segmentar_imagem(sys.argv[1])
