from llama_index.core.schema import NodeWithScore

from core.config import get_settings


class ScoreFilterPostprocessor:
    def __init__(
        self,
        absolute_threshold: float | None = None,
        relative_threshold: float | None = None,
    ) -> None:
        settings = get_settings()
        self.absolute_threshold = absolute_threshold or settings.rerank_absolute_score_threshold
        self.relative_threshold = relative_threshold or settings.rerank_relative_score_threshold

    def postprocess_nodes(self, nodes: list[NodeWithScore]) -> list[NodeWithScore]:
        if not nodes:
            return []

        # 先按检索分数从高到低排序，保证后续相对差异以最高分为基准。
        sorted_nodes = sorted(nodes, key=lambda item: item.score or 0.0, reverse=True)
        # 第一层过滤：绝对分数阈值，去掉明显不相关的低分片段。
        absolute_filtered = [
            item for item in sorted_nodes if (item.score or 0.0) >= self.absolute_threshold
        ]
        if not absolute_filtered:
            return []

        best_score = absolute_filtered[0].score or 0.0
        if best_score <= 0:
            return []

        final_nodes = []
        for item in absolute_filtered:
            score = item.score or 0.0
            # 第二层过滤：与最高分相比，如果相对差异超过阈值，说明后续结果质量出现断层。
            relative_diff = (best_score - score) / best_score
            if relative_diff > self.relative_threshold:
                break
            final_nodes.append(item)

        return final_nodes


def get_score_filter_postprocessor() -> ScoreFilterPostprocessor:
    return ScoreFilterPostprocessor()
