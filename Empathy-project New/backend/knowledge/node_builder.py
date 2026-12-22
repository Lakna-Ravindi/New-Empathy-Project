def build_node(block, node_type, node_id, parent_id=None):

    text = block.get("text", "").strip()
    explicit_title = block.get("title", "").strip()
    title = (explicit_title or text)[:120]

    node = {
        "id": node_id,
        "title": title,
        "type": node_type,
        "content": text,
        "page": block.get("page"),
        "parent_id": parent_id,
    }

    if block.get("source_kind"):
        node["source_kind"] = block["source_kind"]

    if block.get("content_subtype"):
        node["content_subtype"] = block["content_subtype"]

    if block.get("structured_data") is not None:
        node["structured_data"] = block["structured_data"]

    return node
