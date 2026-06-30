from core.postprocessor import get_score_filter_postprocessor
from core.prompt_template import render_prompt
from core.retriever import get_hybrid_retriever
from core.siliconflow_client import chat
from core.vector_store import configure_llama_index


def query_knowledge_base(question: str, top_k: int | None = None, prompt_template: str | None = None) -> dict:
    configure_llama_index()
    # 先执行混合检索，召回候选节点；这里可能包含向量召回和 BM25 召回的融合结果。
    retriever = get_hybrid_retriever(top_k=top_k)
    retrieved_nodes = retriever.retrieve(question)
    # 再执行后处理过滤，去掉低分或与最高分差距过大的候选节点。
    postprocessor = get_score_filter_postprocessor()
    processed_nodes = postprocessor.postprocess_nodes(retrieved_nodes)

    sources = []
    context_parts = []
    for index, item in enumerate(processed_nodes, start=1):
        # metadata_mode="none" 只取正文内容，metadata 单独返回，避免污染大模型上下文。
        text = item.node.get_content(metadata_mode="none")
        metadata = item.node.metadata
        context_parts.append(f"[资料{index}]\n{text}")
        sources.append(
            {
                "score": item.score,
                "text": text,
                "metadata": metadata,
            }
        )

    context = "\n\n".join(context_parts)
    # 将召回文本填入 {context}，将用户问题填入 {question}，形成最终发送给大模型的 Prompt。
    final_prompt = render_prompt(question=question, context=context, prompt_template=prompt_template)
    # 最终回答由线上大模型生成，检索片段只作为依据，不直接原样返回为答案。
    llm_response = chat(
        messages=[
            {"role": "system", "content": "你是一个有用、严谨的知识库问答助手。"},
            {"role": "user", "content": final_prompt},
        ]
    )
    answer = llm_response["choices"][0]["message"]["content"]

    return {
        "answer": answer,
        "prompt": final_prompt,
        "sources": sources,
        "retrieved_count": len(retrieved_nodes),
        "postprocessed_count": len(processed_nodes),
        "raw_llm_response": llm_response,
    }
