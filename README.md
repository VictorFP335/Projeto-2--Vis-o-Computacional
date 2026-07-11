# ☀️ Detecção de Defeitos em Células Fotovoltaicas com Transfer Learning

Projeto final da disciplina de **Visão Computacional** — PUC Campinas (2026).

Aplicação de *Transfer Learning* com **ResNet50** para classificar defeitos em células solares a partir de imagens de eletroluminescência (EL), utilizando o [ELPV Dataset](https://github.com/zae-bayern/elpv-dataset).

<p align="center">
  <img src="imgs/amostras_dataset.png" width="800" alt="Amostras do dataset ELPV">
</p>

---

## 📋 Índice

- [Objetivo](#-objetivo)
- [Dataset](#-dataset)
- [Metodologia](#-metodologia)
- [Resultados](#-resultados)
- [Como executar](#-como-executar)
- [Estrutura do repositório](#-estrutura-do-repositório)
- [Conclusões](#-conclusões)

---

## 🎯 Objetivo

Automatizar o controle de qualidade de painéis solares por meio de um classificador de Deep Learning capaz de identificar a **severidade de defeitos** em células fotovoltaicas a partir de imagens de eletroluminescência, reaproveitando uma rede convolucional pré-treinada em um domínio genérico (ImageNet) e adaptando-a para um domínio industrial altamente especializado.

## 🗂 Dataset

O projeto utiliza o **ELPV Dataset** (Electroluminescence Photovoltaic Cell Images):

- **2.624 imagens** em tons de cinza, resolução original 300×300 px
- Redimensionadas para 224×224 px (padrão ResNet50) e replicadas em 3 canais para simular RGB
- Divisão estratificada: **70% treino / 15% validação / 15% teste**

| Classe | Descrição | Probabilidade de defeito | Nº imagens | % do total |
|---|---|---|---|---|
| 0 | Funcional | 0% | 1.508 | 57,5% |
| 1 | Defeito Leve | ~33% | 295 | 11,2% |
| 2 | Defeito Moderado | ~67% | 106 | 4,0% |
| 3 | Defeito Grave | 100% | 715 | 27,2% |

<p align="center">
  <img src="imgs/distribuicao_classes.png" width="700" alt="Distribuição de classes">
</p>

> ⚠️ O dataset apresenta forte **desbalanceamento de classes**, especialmente na classe "Defeito Moderado" (4% do total), o que impacta diretamente as métricas de avaliação.

## 🧠 Metodologia

Arquitetura base: **ResNet50** pré-treinada no ImageNet, treinada em duas fases consecutivas:

### Fase 1 — Feature Extraction
- Backbone da ResNet50 totalmente **congelado** (`requires_grad = False`)
- Camada final (`fc`) substituída por uma nova camada linear (`in_features=2048`, `out_features=4`)
- 10 épocas, learning rate `1e-3`, otimizador Adam

### Fase 2 — Fine-Tuning
- Últimas camadas (`layer4`, `avgpool`, `fc`) **descongeladas**
- Learning rate reduzido para `1e-4`, evitando *catastrophic forgetting*
- 10 épocas adicionais

<p align="center">
  <img src="imgs/fase1_vs_fase2.png" width="800" alt="Curvas de treino - Fase 1 vs Fase 2">
</p>

## 📊 Resultados

**Avaliação no conjunto de teste (394 imagens nunca vistas pelo modelo):**

- **Loss:** 0.7849
- **Acurácia:** 71,32%

| Classe | Precision | Recall | F1-score | Suporte |
|---|---|---|---|---|
| Funcional | 0.72 | 0.93 | 0.81 | 227 |
| Defeito Leve | 0.57 | 0.09 | 0.16 | 44 |
| Defeito Moderado | 0.00 | 0.00 | 0.00 | 16 |
| Defeito Grave | 0.71 | 0.63 | 0.67 | 107 |

<p align="center">
  <img src="imgs/matriz_confusao.png" width="800" alt="Matriz de confusão">
</p>

O modelo apresentou **excelente separação entre células totalmente funcionais e células com falha estrutural grave** — a distinção mais relevante para triagem industrial. As classes intermediárias (Defeito Leve e Moderado) tiveram desempenho mais baixo, refletindo tanto a escassez de amostras quanto a subjetividade visual na fronteira entre níveis de severidade.

<p align="center">
  <img src="imgs/exemplos_predicoes.png" width="800" alt="Exemplos de predições do modelo">
</p>

## 🚀 Como executar

O notebook foi desenvolvido para rodar no **Google Colab**.

1. Abra `Projeto2_VisaoComputacional_ELPV.ipynb` no Colab
2. Execute as células em ordem — o dataset ELPV é clonado automaticamente via `git clone`
3. Dependências instaladas na primeira célula: `torchinfo`, `seaborn`, `scikit-learn` (demais bibliotecas já vêm no ambiente do Colab: `torch`, `torchvision`, `pandas`, `matplotlib`)
4. Ao final, o modelo treinado é salvo em `elpv_resnet50_finetuned.pth`, junto com metadados (classes, tamanho de imagem, normalização) para facilitar o reuso

```python
checkpoint = torch.load('elpv_resnet50_finetuned.pth', map_location=DEVICE)
model = build_model(checkpoint['num_classes'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

## 📁 Estrutura do repositório

```
.
├── Projeto2_VisaoComputacional_ELPV.ipynb   # Notebook completo do projeto
├── RELATÓRIO_TÉCNICO_DE_PROJETO_2-CV.pdf    # Relatório técnico da disciplina
├── imgs/                                     # Gráficos e visualizações gerados no notebook
└── README.md
```

## ✅ Conclusões

1. **Transfer Learning funciona mesmo entre domínios distantes**: apesar do ImageNet ser composto por fotos RGB do cotidiano, os filtros de baixo nível (bordas, texturas) aprendidos se mostraram uma base útil para imagens de eletroluminescência.
2. **Estratégia de duas fases é eficaz com poucos dados**: o encadeamento de feature extraction + fine-tuning com learning rate reduzido permitiu treinar uma rede de 50 camadas com apenas ~2.600 imagens, sem overfitting severo.
3. **Desbalanceamento de classes é o principal gargalo**: as classes minoritárias (Leve e Moderado) exigiriam técnicas adicionais (oversampling, class weighting, focal loss) para melhorar o recall.
4. **Aplicação prática relevante**: a automação dessa triagem pode reduzir custos de manutenção manual e apoiar inspeções preventivas em escala industrial, contribuindo para a eficiência de parques solares.

---

*Projeto desenvolvido para fins acadêmicos — PUC Campinas, 2026.*
