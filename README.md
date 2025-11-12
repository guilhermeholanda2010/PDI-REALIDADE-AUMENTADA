# DeepArUco++ Realidade Aumentada

Projeto de Realidade Aumentada utilizando DeepArUco++ para detecção de marcadores ArUco e renderização 3D.

## 🚀 Início Rápido

### Instalação

1. Instale as dependências:
```bash
pip3 install --user -r requirements.txt
```

2. Verifique a instalação:
```bash
python3 test_setup.py
```

### Execução Rápida

Execute o launcher interativo:
```bash
python3 run.py
```

Ou execute os scripts diretamente:

```bash
# Demo com imagem estática (recomendado para começar)
python3 mydemo.py

# AR em tempo real
python3 myapp.py
```

## 📁 Estrutura do Projeto

```
realidade_aumentada/
├── impl/              # Módulos internos do DeepArUco
├── models/            # Modelos pré-treinados (.pt, .h5)
├── examples/          # Imagens de exemplo e assets
├── keypoints.py       # Script de diagnóstico
├── teste_deeparuco.py # Teste básico em tempo real
├── mydemo.py          # Demo com imagem estática
└── myapp.py           # Aplicação completa de AR
```

## Instalação

1. Instale as dependências:
```bash
pip install -r requirements.txt
```

## Scripts Disponíveis

### 1. `keypoints.py` - Diagnóstico de Keypoints
Captura um frame da webcam e analisa se o modelo detecta os keypoints (cantos) do marcador.

```bash
python keypoints.py
```

### 2. `teste_deeparuco.py` - Teste Básico em Tempo Real
Abre a webcam e detecta marcadores ArUco em tempo real (apenas bounding box).

```bash
python teste_deeparuco.py
```
- Pressione `q` para sair

### 3. `mydemo.py` - Demo com Imagem Estática
Processa uma imagem estática e sobrepõe eixos 3D nos marcadores detectados.

```bash
python mydemo.py [imagem_entrada] [imagem_saida]
```

Exemplo:
```bash
python mydemo.py examples/flyingaruco_1.jpg examples/resultado.jpg
```

### 4. `myapp.py` - Aplicação Completa de AR
Aplicação interativa em tempo real com múltiplos modos de visualização.

```bash
python myapp.py
```

**Controles:**
- `m` - Trocar modo (Eixos → Imagem → Modelo 3D)
- `q` - Sair

**Modos disponíveis:**
- **AXIS**: Desenha eixos 3D (X=Vermelho, Y=Verde, Z=Azul)
- **IMAGE**: Sobrepõe uma imagem 2D
- **OBJ_3D**: Renderiza modelo 3D em wireframe

## Modelos Necessários

Certifique-se de que a pasta `models/` contém:
- `det_luma_bnc_s.pt` - Detector YOLO
- `reg_hmap_16.h5` - Regressor de cantos

## Dependências Principais

- **OpenCV**: Processamento de imagem e visão computacional
- **Ultralytics YOLO**: Detecção de objetos
- **TensorFlow**: Redes neurais para refinamento
- **Shapely**: Geometria computacional
- **SciPy**: Operações científicas

## ✅ Status do Projeto

**Todos os componentes estão funcionais!**

- ✅ Dependências instaladas
- ✅ Modelos carregados corretamente
- ✅ Detecção de marcadores ArUco funcionando
- ✅ Estimativa de pose 3D operacional
- ✅ Renderização de AR (eixos, imagens, modelos 3D)

### Resultado de Teste

O `mydemo.py` foi testado com sucesso e detectou 5 marcadores ArUco, calculando suas poses 3D corretamente:

```
MSG: 5 candidatos detectados.
MSG: 5 marcadores confirmados para AR.
  -> Marcador 0: Pose 3D calculada com sucesso.
  -> Marcador 1: Pose 3D calculada com sucesso.
  -> Marcador 2: Pose 3D calculada com sucesso.
  -> Marcador 3: Pose 3D calculada com sucesso.
  -> Marcador 4: Pose 3D calculada com sucesso.
```

## 🔧 Ajustes Realizados

- ✅ Corrigidos caminhos de arquivos (Windows → macOS)
- ✅ Removidos imports duplicados
- ✅ Adicionado tratamento para tf-keras legacy
- ✅ Criado script de teste de ambiente
- ✅ Criado launcher interativo
- ✅ Documentação completa adicionada

## Notas

- Os modelos foram treinados especificamente para marcadores ArUco
- A calibração da câmera é aproximada; para precisão máxima, faça calibração manual
- O tamanho do marcador padrão é 5cm (ajuste `MARKER_SIZE` conforme necessário)

