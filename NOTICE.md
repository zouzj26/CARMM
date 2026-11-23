# CARMM

**Cross-Granularity Adaptation via Prompt-Resource and Message Modulation for Few-Shot Graph Learning**

Zhijie Zou, Xin He, and Xin Wang · Jilin University  
Zhijie Zou and Xin He contributed equally.

CARMM is a graph prompt-tuning framework for few-shot node and graph classification. It connects the context of each input to the features transmitted along its edges while keeping the pre-trained encoder fixed.

Compatibility-Aware Multi-Scale Prompting (CAMP) uses summaries from multiple propagation depths to adapt a shared prompt bank to each input. The source and target representations determine how the adapted anchors are combined into a prompt for each directed message. Prompt-Conditioned Message Modulation (PCMM) uses that prompt both to scale individual source-node features by bounded factors and to inject task-relevant information into the message.

[Paper citation](CITATION.cff) · [Corresponding author, Xin Wang](mailto:xinwang@jlu.edu.cn)
