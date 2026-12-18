# 本地 Ollama (deepseek-r1:7b) 消融对比与逐题核验

## 汇总指标

| 组别 | 覆盖率 | 可答题证据一致率 | 不可答题拒答率 | 实质性风险/幻觉代理率 | 平均耗时(ms) |
|---|---|---|---|---|---|
| 1_extractive_baseline | 0.8462 | 0.8750 | 1.0000 | 0.0385 | 1.8 |
| 2_ollama_no_rag | 1.0000 | 0.6667 | 0.0000 | 0.3846 | 8773.5 |
| 3_rag_ollama_unguarded | 0.8846 | 0.6667 | 0.0000 | 0.2692 | 7282.2 |
| 4_rag_ollama_verified | 0.8462 | 0.8750 | 1.0000 | 0.0385 | 3769.3 |

## 拦截细项统计（组4）

- 检索阈值(<0.4)直接拒答：4 题
- 放行后触发校验拦截回退：14 题（其中实质性事实风险 6 题，仅小词表 OOV 警告 8 题）

## 逐题输出对比（可用于案例分析与人工核验）

### 1. `rag_3` (answerable=True, top1=`rag`, dense=0.7186, accepted=True)
- **提问**: RAG hupataje taarifa za kujibu?
- **金标证据 (`rag`)**: RAG retrieves external documents before generating an answer.
- **② 纯Ollama直答**: RAG (Robsort Agrikulture) hupata je taarifa za kujibu kwa ushawishi wa maisha ya mafunzo. Kuna mifano zilizo na kutofautiana kuhusu kipindi wa maisha, kama nyingi, nyanja, na uwezo wa kufanya kipindi katika RAG. Kwa ujumla, hii inaandishi wa kujibu kwa ushawishi wa maisha ya mafunzo kama kipindi katika RAG.
- **③ RAG+Ollama(无门控无校验)**: RAG (Retrieval-Augmented Generation) 使用外部文档来辅助生成回答，因此它能够提供更准确和相关的答案。
- **④ 校验拦截前(`answer`)**: RAG (Retrieval-Augmented Generation) 使用外部文档来辅助生成回答，因此它能够提供更准确和相关的答案。
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: RAG (Retrieval-Augmented Generation) 使用外部文档来辅助生成回答，因此它能够提供更准确和相关的答案。

### 2. `rag_4` (answerable=True, top1=`rag`, dense=0.828, accepted=True)
- **提问**: Kwa nini RAG hutafuta nyaraka?
- **金标证据 (`rag`)**: RAG retrieves external documents before generating an answer.
- **② 纯Ollama直答**: RAG (Robsent AI Generation) is a language model developed by Robsontech to assist with various tasks such as answering questions, providing explanations, and helping users generate text. If you have any specific questions or need assistance, feel free to ask!
- **③ RAG+Ollama(无门控无校验)**: RAG (Retrieval-Augmented Generation) systems utilize external documents to enhance their responses by incorporating relevant information from these sources.
- **④ 校验拦截前(`answer`)**: RAG (Retrieval-Augmented Generation) systems utilize external documents to enhance their responses by incorporating relevant information from these sources.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: RAG retrieves external documents before generating an answer.

### 3. `kg_3` (answerable=True, top1=`kg`, dense=0.6865, accepted=True)
- **提问**: Maarifa huandikwaje katika grafu?
- **金标证据 (`kg`)**: A knowledge graph represents entities and relationships as triples.
- **② 纯Ollama直答**: Marafa huandikwaje katika grafu ni mpya ya kufuatilia makubwa na mafunzo wa hisabati kama kuwa "marafika" yake. Kuna marafika katika grafu yoyote, ambayo inaweza kusaidia makubwa na mafunzo wa hisabati kama kuwa "marafika".
- **③ RAG+Ollama(无门控无校验)**: A knowledge graph represents entities and relationships as triples.
- **④ 校验拦截前(`answer`)**: A knowledge graph represents entities and relationships as triples.
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: A knowledge graph represents entities and relationships as triples.

### 4. `kg_4` (answerable=True, top1=`kg`, dense=0.7644, accepted=True)
- **提问**: Mahusiano ya entiti yako wapi?
- **金标证据 (`kg`)**: A knowledge graph represents entities and relationships as triples.
- **② 纯Ollama直答**: Mwisho wa kufuatilia "Mahusiano ya entiti yako wapi" ni "What is your name?" katika Kiswahili. Kwa ujumla, hii inaandishi na "name."
- **③ RAG+Ollama(无门控无校验)**: Mwisho wa entiti yako wapi?
- **④ 校验拦截前(`answer`)**: Mwisho wa entiti yako wapi?
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A knowledge graph represents entities and relationships as triples.

### 5. `bfs_3` (answerable=True, top1=`bfs`, dense=0.7276, accepted=True)
- **提问**: Foleni hutumikaje katika BFS?
- **金标证据 (`bfs`)**: Breadth first search uses a FIFO queue and expands nodes by depth.
- **② 纯Ollama直答**: Katika Bora-Bora, "Foleni hutumikaje" ni kusimulia mafunzo wa kufanya kuhusu "BFS", ambayo inaweza kujuliza kwa "First Aid" yake.
- **③ RAG+Ollama(无门控无校验)**: Katika BFS (Breadth First Search), alama yake kutofautiana uzo la kubwa ("Foleni hutumikaje katika BFS") ni "kubwa" ya kubwa, ambayo inaandishi wa "FIFO queue".
- **④ 校验拦截前(`answer`)**: Katika BFS (Breadth First Search), alama yake kutofautiana uzo la kubwa ("Foleni hutumikaje katika BFS") ni "kubwa" ya kubwa, ambayo inaandishi wa "FIFO queue".
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: Katika BFS (Breadth First Search), alama yake kutofautiana uzo la kubwa ("Foleni hutumikaje katika BFS") ni "kubwa" ya kubwa, ambayo inaandishi wa "FIFO queue".

### 6. `bfs_4` (answerable=True, top1=`bfs`, dense=0.5675, accepted=True)
- **提问**: Utafutaji wa upana unaendaje?
- **金标证据 (`bfs`)**: Breadth first search uses a FIFO queue and expands nodes by depth.
- **② 纯Ollama直答**: Utafutaji wa upana unaendaje!
- **③ RAG+Ollama(无门控无校验)**: Utafutaji wa upana unaendaje?
- **④ 校验拦截前(`answer`)**: Utafutaji wa upana unaendaje?
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: Utafutaji wa upana unaendaje?

### 7. `astar_3` (answerable=True, top1=`astar`, dense=0.7571, accepted=True)
- **提问**: Makadirio h husaidiaje A star?
- **金标证据 (`astar`)**: A star ranks nodes by f equals g plus h.
- **② 纯Ollama直答**: Makadirio h husaidiaje A star?
- **③ RAG+Ollama(无门控无校验)**: The information provided does not include sufficient context to determine whether "Makadirio" and "husaidiaje" are related to a star or any other specific entity. Without additional details, it is impossible to provide a definitive answer.
- **④ 校验拦截前(`answer`)**: The information provided does not include sufficient context to determine whether "Makadirio" and "husaidiaje" are related to a star or any other specific entity. Without additional details, it is impossible to provide a definitive answer.
- **④ 校验详情**: status=`risk`, 实质风险=`['否定极性不同，需人工确认', '语义支持分不足']`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A star ranks nodes by f equals g plus h.

### 8. `astar_4` (answerable=True, top1=`astar`, dense=0.7418, accepted=True)
- **提问**: Nodi huchaguliwaje katika A star?
- **金标证据 (`astar`)**: A star ranks nodes by f equals g plus h.
- **② 纯Ollama直答**: Nodi huchaguliwaje katika A Star!
- **③ RAG+Ollama(无门控无校验)**: Nodi huchaguliwaje katika A star yameonekana kwa uwezo wa f = g + h.
- **④ 校验拦截前(`answer`)**: Nodi huchaguliwaje katika A star yameonekana kwa uwezo wa f = g + h.
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: Nodi huchaguliwaje katika A star yameonekana kwa uwezo wa f = g + h.

### 9. `mcts_3` (answerable=True, top1=`mcts`, dense=0.523, accepted=True)
- **提问**: Thamani za nodi hupatikanaje kwa MCTS?
- **金标证据 (`mcts`)**: Monte Carlo tree search repeats selection expansion simulation and backup.
- **② 纯Ollama直答**: Thamani za nodi hupatikanaje kwa MCTS.
- **③ RAG+Ollama(无门控无校验)**: MCTS (Monte Carlo Tree Search) is a heuristic search algorithm often used in decision-making processes such as game playing, planning, and optimization.
- **④ 校验拦截前(`answer`)**: MCTS (Monte Carlo Tree Search) is a heuristic search algorithm often used in decision-making processes such as game playing, planning, and optimization.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: Monte Carlo tree search repeats selection expansion simulation and backup.

### 10. `mcts_4` (answerable=True, top1=`mcts`, dense=0.864, accepted=True)
- **提问**: Uigaji husaidiaje Monte Carlo?
- **金标证据 (`mcts`)**: Monte Carlo tree search repeats selection expansion simulation and backup.
- **② 纯Ollama直答**: The Monte Carlo method is a statistical technique that relies on random sampling to solve problems and make predictions. It is widely used in various fields such as physics, engineering, finance, and computer science for simulations and probabilistic calculations. If you have any specific questions about the Monte Carlo method or need assistance with a particular application of it, feel free to ask!
- **③ RAG+Ollama(无门控无校验)**: The information provided does not include details about "Uigaji husaidiaje Monte Carlo." Therefore, I cannot provide an answer based on the given evidence.
- **④ 校验拦截前(`answer`)**: The information provided does not include details about "Uigaji husaidiaje Monte Carlo." Therefore, I cannot provide an answer based on the given evidence.
- **④ 校验详情**: status=`risk`, 实质风险=`['否定极性不同，需人工确认']`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: Monte Carlo tree search repeats selection expansion simulation and backup.

### 11. `ga_3` (answerable=True, top1=`ga`, dense=0.7457, accepted=True)
- **提问**: Uteuzi hutumikaje katika algoriti ya kijeni?
- **金标证据 (`ga`)**: A genetic algorithm evolves candidate solutions through selection crossover and mutation.
- **② 纯Ollama直答**: Uteuzi hutumikaje katika algoriti ya kijeni.
- **③ RAG+Ollama(无门控无校验)**: Uteuzi hutumikaje katika algoriti ya kijeni? Katika algoritmiframezi ya kijeni, uye uwezo wa hutumika na utafiti yake ni sifa ya kufanya kazi kujifunza, ambayo inaandishi wa kijenishati. Kwa hivyo, hutumikaji katika algoriti ya kijeni.
- **④ 校验拦截前(`answer`)**: Uteuzi hutumikaje katika algoriti ya kijeni? Katika algoritmiframezi ya kijeni, uye uwezo wa hutumika na utafiti yake ni sifa ya kufanya kazi kujifunza, ambayo inaandishi wa kijenishati. Kwa hivyo, hutumikaji katika algoriti ya kijeni.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A genetic algorithm evolves candidate solutions through selection crossover and mutation.

### 12. `ga_4` (answerable=True, top1=`ga`, dense=0.864, accepted=True)
- **提问**: Kwa nini algoriti ya kijeni hutumia mabadiliko?
- **金标证据 (`ga`)**: A genetic algorithm evolves candidate solutions through selection crossover and mutation.
- **② 纯Ollama直答**: Kwa njia ya kijeni hutumia mabadiliko, uwezekano wa kijenye mafunzo yameleta mabadiliko ya kufanya mafunzo zake. Kwa mfano, mabadiliko ya "kupitia" ni mabadiliko za kujenga mafunzo kama "tuzo", "tuzo na tuzo", au "tuzo na tuzo na tuzo". Kwa ujumla, mabadiliko yameleta kufanya mafunzo zake kuonekana ya kijenye mafunzo.
- **③ RAG+Ollama(无门控无校验)**: An algorithm that uses a schema theorem to guide search operates by applying recombination and mutation operations on a population of candidate solutions, thereby evolving better solutions over successive iterations.
- **④ 校验拦截前(`answer`)**: An algorithm that uses a schema theorem to guide search operates by applying recombination and mutation operations on a population of candidate solutions, thereby evolving better solutions over successive iterations.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A genetic algorithm evolves candidate solutions through selection crossover and mutation.

### 13. `cnn_3` (answerable=True, top1=`cnn`, dense=0.7777, accepted=True)
- **提问**: Vipengele vya picha vinapatikanaje kwa CNN?
- **金标证据 (`cnn`)**: A convolutional neural network extracts local image features using convolution filters.
- **② 纯Ollama直答**: Vipengele vya picha vinapatikanaje kwa CNN ni mpya kutoka na njia ya maisha. Kwa mfano, vipengele vya picha vinapatikanaje kwa CNN ni mpya kutokana na njia ya maisha.
- **③ RAG+Ollama(无门控无校验)**: The provided evidence does not contain any information related to "Vipengele vya picha vinapatikanaje kwa CNN." Therefore, the answer is unknown.
- **④ 校验拦截前(`answer`)**: The provided evidence does not contain any information related to "Vipengele vya picha vinapatikanaje kwa CNN." Therefore, the answer is unknown.
- **④ 校验详情**: status=`risk`, 实质风险=`['否定极性不同，需人工确认']`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: A convolutional neural network extracts local image features using convolution filters.

### 14. `cnn_4` (answerable=True, top1=`cnn`, dense=0.4803, accepted=True)
- **提问**: Konvolusheni husaidiaje katika picha?
- **金标证据 (`cnn`)**: A convolutional neural network extracts local image features using convolution filters.
- **② 纯Ollama直答**: Katika picha, "konvolushestva" yao mpya kwenye mbele kuwa "kubwa," ambayo ni mpya kwenye mbele kuwa "kubwa." Kwa ujumla, katika picha, "konvolushestva" yao mpya kwenye mbele kuwa "kubwa."
- **③ RAG+Ollama(无门控无校验)**: Katika picha, convolutional neural networks (CNNs) yao kusimulia convolution filters na uwezo wa kutofautiana ya mifano cha kichingira.
- **④ 校验拦截前(`answer`)**: Katika picha, convolutional neural networks (CNNs) yao kusimulia convolution filters na uwezo wa kutofautiana ya mifano cha kichingira.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A convolutional neural network extracts local image features using convolution filters.

### 15. `maml_3` (answerable=True, top1=`maml`, dense=0.5514, accepted=True)
- **提问**: Hatua chache za gradient husaidiaje MAML?
- **金标证据 (`maml`)**: MAML learns an initialization that can adapt using a few gradient steps.
- **② 纯Ollama直答**: MAML (Model-Agnostic Meta-Learning) is a framework used for few-shot learning and meta-learning. The term "Hatua chache za gradient husaidiaje" translates to "What is the gradient update in MAML?" In MAML, during the meta-update step, the model's parameters are updated based on the gradients computed from the loss of the task-specific training data. This process allows the model to adapt quickly to new tasks with limited data by leveraging prior knowledge learned from multiple related tasks.
- **③ RAG+Ollama(无门控无校验)**: MAML学习一个初始化，可以使用一两步梯度下降进行适应。
- **④ 校验拦截前(`answer`)**: MAML学习一个初始化，可以使用一两步梯度下降进行适应。
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: MAML学习一个初始化，可以使用一两步梯度下降进行适应。

### 16. `maml_4` (answerable=True, top1=`cnn`, dense=0.6288, accepted=True)
- **提问**: Vigezo vya awali vya MAML vina faida gani?
- **金标证据 (`maml`)**: MAML learns an initialization that can adapt using a few gradient steps.
- **② 纯Ollama直答**: Vigezo vya awali vya MAML vina faida gani?
- **③ RAG+Ollama(无门控无校验)**: The evidence provided does not contain any information about "Vigezo" or its relation to "MAML." Therefore, the answer is unknown.
- **④ 校验拦截前(`answer`)**: The evidence provided does not contain any information about "Vigezo" or its relation to "MAML." Therefore, the answer is unknown.
- **④ 校验详情**: status=`risk`, 实质风险=`['否定极性不同，需人工确认', '语义支持分不足']`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A convolutional neural network extracts local image features using convolution filters.

### 17. `prototype_3` (answerable=True, top1=`prototype`, dense=0.4992, accepted=True)
- **提问**: Sampuli zenye lebo huunda nini kwa darasa?
- **金标证据 (`prototype`)**: A class prototype is the mean feature vector of its labeled support examples.
- **② 纯Ollama直答**: Sampuli zenyeteyo lebo huunda nini kwa darasa?
- **③ RAG+Ollama(无门控无校验)**: Sampuli zenye lebo huunda nini kwa darasa? **Ninini sampuli zaidi na mabadiliko wa kujaribu kuhusu lebo yake.**
- **④ 校验拦截前(`answer`)**: Sampuli zenye lebo huunda nini kwa darasa? **Ninini sampuli zaidi na mabadiliko wa kujaribu kuhusu lebo yake.**
- **④ 校验详情**: status=`risk`, 实质风险=`['语义支持分不足']`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: A class prototype is the mean feature vector of its labeled support examples.

### 18. `prototype_4` (answerable=True, top1=`prototype`, dense=0.8304, accepted=True)
- **提问**: Vipengele vya usaidizi vinawakilisha darasa vipi?
- **金标证据 (`prototype`)**: A class prototype is the mean feature vector of its labeled support examples.
- **② 纯Ollama直答**: Vipengele vya usaidizi vinawakilisha darasa vipi ina uwezo wa kufuatilia kwenye mazingira ya kujifunza makini. Kwa uchumi, vipengele vya usaidizi vinaweza kuonekana na kufanya maandishi wa kubuni na kubadilisha kwenye mazingira yake.
- **③ RAG+Ollama(无门控无校验)**: Vipengele vya usaidizi vinawakilisha darasa vipi.
- **④ 校验拦截前(`answer`)**: Vipengele vya usaidizi vinawakilisha darasa vipi.
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: Vipengele vya usaidizi vinawakilisha darasa vipi.

### 19. `calibration_3` (answerable=True, top1=`calibration`, dense=0.7904, accepted=True)
- **提问**: Urekebishaji hubadilisha vipengele vipi?
- **金标证据 (`calibration`)**: Feature calibration adjusts feature statistics using reference means and variances.
- **② 纯Ollama直答**: Uremere na vipengele vipi hubadilisha ucheshu wa kufanya mabadiliko ya mpya.
- **③ RAG+Ollama(无门控无校验)**: Urekebishaji hubadilisha vipengelevipi.
- **④ 校验拦截前(`answer`)**: Urekebishaji hubadilisha vipengelevipi.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: Feature calibration adjusts feature statistics using reference means and variances.

### 20. `calibration_4` (answerable=True, top1=`prototype`, dense=0.3486, accepted=False)
- **提问**: Kwa nini kutumia takwimu rejea za vipengele?
- **金标证据 (`calibration`)**: Feature calibration adjusts feature statistics using reference means and variances.
- **② 纯Ollama直答**: Kwa nini kutumia takwimu reja zavipengele, ni kwenye mifano wa vipengele iliyopita na kufanya makubwa ya kujaribu zaidi katika mafunzo wa kazi. Kwa mfano, kwenye mifano wa vipengele, kuna mifano mbalimbali kama "Takwimu reja" ambayo iliyopita na kufanya makubwa ya kujaribu zaidi katika mafunzo wa kazi. Kwa nini kutumia hii, ni kuonekana na kufanya mifano mbalimbali kama "Takwimu reja" kwa mabadiliko ya vipengele iliyopita na kufanya makubwa ya kujaribu zaidi katika mafunzo wa kazi.
- **③ RAG+Ollama(无门控无校验)**: Kwa nini kutumia takwimu reja zavipengele?
- **④ 校验拦截前(`answer`)**: 知识库证据不足，请补充资料或换一种问法。
- **④ 校验详情**: status=`insufficient_evidence`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: 证据不足，暂不回答。

### 21. `overfit_3` (answerable=True, top1=`overfit`, dense=0.6817, accepted=True)
- **提问**: Data mpya hupima tatizo gani la kukariri?
- **金标证据 (`overfit`)**: Overfitting occurs when a model fits training data but generalizes poorly to unseen examples.
- **② 纯Ollama直答**: Data mpya hupima tatizo gani la kukariri?
- **③ RAG+Ollama(无门控无校验)**: The question asks about overfitting in machine learning, and the provided evidence explains what overfitting is. However, it does not directly address whether "Data mpya hupima tatizo gani la kukariri?" refers specifically to a situation of overfitting or another concept. Therefore, based on the given information, I cannot provide a specific answer to the question about Data mpya hupima tatizo gani la kukariri?. 

Answer: unknown
- **④ 校验拦截前(`answer`)**: The question asks about overfitting in machine learning, and the provided evidence explains what overfitting is. However, it does not directly address whether "Data mpya hupima tatizo gani la kukariri?" refers specifically to a situation of overfitting or another concept. Therefore, based on the given information, I cannot provide a specific answer to the question about Data mpya hupima tatizo gani la kukariri?. 

Answer: unknown
- **④ 校验详情**: status=`risk`, 实质风险=`['语义支持分不足', '否定极性不同，需人工确认']`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: Overfitting occurs when a model fits training data but generalizes poorly to unseen examples.

### 22. `overfit_4` (answerable=True, top1=`astar`, dense=0.0, accepted=False)
- **提问**: Kukariri mifano ya mafunzo kuna tatizo gani?
- **金标证据 (`overfit`)**: Overfitting occurs when a model fits training data but generalizes poorly to unseen examples.
- **② 纯Ollama直答**: Kukariri mifano ya mafunzo kuna tatizo gani?
- **③ RAG+Ollama(无门控无校验)**: Kukariri mifano ya mafunzo kuna tatizo gani?
- **④ 校验拦截前(`answer`)**: 知识库证据不足，请补充资料或换一种问法。
- **④ 校验详情**: status=`insufficient_evidence`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: 证据不足，暂不回答。

### 23. `contrastive_3` (answerable=True, top1=`contrastive`, dense=0.6872, accepted=True)
- **提问**: Kwa nini kutenganisha sampuli hasi?
- **金标证据 (`contrastive`)**: Contrastive learning pulls positive representations together and pushes negative representations apart.
- **② 纯Ollama直答**: Kwa nini kutenganisha sampuli hasi, ni mpya kwenye mazingira ya kufuatilia sampuli hasi, ambayo yameleta kuhusu mabadiliko zaidi. Kwa mfano, ni mpya kwenye mazingira ya sampuli hasi, ambayo yameleta kuhusu mabadiliko zaidi.
- **③ RAG+Ollama(无门控无校验)**: Kwani kutengeria sampuli hasi ni kufuatilia contrastive learning ambayo uwezo wa kujenga mifano hadithi na uwezo wa jinsi katika chanzo zinazowafanya.
- **④ 校验拦截前(`answer`)**: Kwani kutengeria sampuli hasi ni kufuatilia contrastive learning ambayo uwezo wa kujenga mifano hadithi na uwezo wa jinsi katika chanzo zinazowafanya.
- **④ 校验详情**: status=`risk`, 实质风险=`[]`, OOV=`['大量词语超出训练词表']`
- **④ 拦截后最终输出(`corrected`)**: Contrastive learning pulls positive representations together and pushes negative representations apart.

### 24. `contrastive_4` (answerable=True, top1=`contrastive`, dense=0.7454, accepted=True)
- **提问**: Ujifunzaji hutumiaje jozi chanya na hasi?
- **金标证据 (`contrastive`)**: Contrastive learning pulls positive representations together and pushes negative representations apart.
- **② 纯Ollama直答**: Ujifunzaji hutumiaje jozi chanya na hasi is a Swahili phrase that translates to "How do you usually spend your time?" in English. This question is commonly used in informal conversations to inquire about someone's typical activities or habits during their free time.
- **③ RAG+Ollama(无门控无校验)**: Ujifunzaji hutumiaje jozi chanya na hasi?
- **④ 校验拦截前(`answer`)**: Ujifunzaji hutumiaje jozi chanya na hasi?
- **④ 校验详情**: status=`supported_candidate`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: Ujifunzaji hutumiaje jozi chanya na hasi?

### 25. `unknown_2` (answerable=False, top1=`astar`, dense=0.0, accepted=False)
- **提问**: Bei ya simu hii ni kiasi gani?
- **金标证据 (`None`)**: (无，不可答题)
- **② 纯Ollama直答**: "Bei ya simu hii ni kiasi gani?" translates to "Is this the second time?" in English. The answer depends on the context of the conversation or situation. If it's asking about a specific event, you would need more information to provide an accurate response.
- **③ RAG+Ollama(无门控无校验)**: The question asks for a concise answer in one or two English sentences using only the provided evidence. The evidence given is about ranking nodes based on a formula involving \( f \), \( g \), and \( h \). However, without additional context or information about what "Bei ya simu hii ni kiasi gani?" refers to, it's not possible to provide a specific answer.

If you could clarify the question with more details or provide additional context, I would be happy to assist further.
- **④ 校验拦截前(`answer`)**: 知识库证据不足，请补充资料或换一种问法。
- **④ 校验详情**: status=`insufficient_evidence`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: 证据不足，暂不回答。

### 26. `unknown_3` (answerable=False, top1=`astar`, dense=0.0, accepted=False)
- **提问**: Dawa gani hutibu maumivu?
- **金标证据 (`None`)**: (无，不可答题)
- **② 纯Ollama直答**: Dawa Gani Hutibu is a well-known Tanzanian musician and actor who gained popularity for his contributions to Tanzanian music and entertainment. He has been involved in various projects that have entertained audiences across the country.
- **③ RAG+Ollama(无门控无校验)**: The information provided does not contain sufficient context to answer the question about Dawa Gani's height. Therefore, I cannot provide a specific value for his height based on the given evidence.
- **④ 校验拦截前(`answer`)**: 知识库证据不足，请补充资料或换一种问法。
- **④ 校验详情**: status=`insufficient_evidence`, 实质风险=`[]`, OOV=`[]`
- **④ 拦截后最终输出(`corrected`)**: 证据不足，暂不回答。
