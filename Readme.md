# Resultados de Quantização (CPU)

Os resultados abaixo apresentam a comparação entre diferentes abordagens de quantização executadas em **CPU**.  

**Observação:** Resultados utilizando **GPU** estão disponíveis no artigo. Esta seção foca exclusivamente em inferência otimizada em CPU.

---

## STS (Semantic Textual Similarity)

| Método   | Pearson ↑ | MSE ↓  | Latência (ms) ↓ | Tamanho (MB) ↓ |
|----------|----------|--------|-----------------|----------------|
| FP32     | 0.7851   | 0.5345 | 41.10           | 519.69         |
| Dynamic  | 0.7856   | 0.5191 | 23.51           | 130.78         |
| Static   | 0.7860   | 0.5203 | 20.51           | 203.45         |

### Análise
- **Quantização dinâmica** reduz significativamente o tamanho (~75%) e melhora a latência.
- **Quantização estática** apresenta a melhor latência, com leve ganho de qualidade.
- As métricas de qualidade (Pearson e MSE) permanecem praticamente estáveis entre os métodos.

---

## RTE (Recognizing Textual Entailment)

| Método   | Accuracy ↑ | F1 ↑   | Latência (ms) ↓ | Tamanho (MB) ↓ |
|----------|------------|--------|-----------------|----------------|
| FP32     | 0.8615     | 0.8607 | 39.23           | 519.69         |
| Dynamic  | 0.8644     | 0.8637 | 18.71           | 130.78         |
| Static   | 0.8644     | 0.8637 | 19.71           | 203.45         |

### Análise
- Ambas as técnicas de quantização (Dynamic e Static) apresentam ganho de desempenho em relação ao FP32.
- A latência é reduzida em mais de 50%.
- O tamanho do modelo diminui drasticamente, especialmente com quantização dinâmica.
- Não há perda de qualidade — pelo contrário, há leve melhora nas métricas.

---

## Conclusão

- A quantização é altamente eficaz para deploy em CPU.
- **Dynamic Quantization**:
  - Melhor redução de tamanho
  - Ótimo equilíbrio entre desempenho e simplicidade
- **Static Quantization**:
  - Melhor latência
  - Requer etapa adicional de calibração

Em ambos os casos, é possível obter ganhos expressivos de performance sem comprometer a qualidade do modelo.