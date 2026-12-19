import {
  Document,
  ImageDocument,
  ImageNode,
  IndexNode,
  MetadataMode,
  ObjectType,
  TextNode,
} from "@llamaindex/core/schema";
import {
  metadataDictToNode,
  nodeToMetadata,
} from "@llamaindex/core/vector-store";
import { beforeEach, describe, expect, test } from "vitest";

describe("Testing VectorStore utils", () => {
  let node: Document;

  beforeEach(() => {
    node = new Document({
      text: "text",
      metadata: { meta1: "Some metadata" },
    });
  });

  test("nodeToMetadata should not modify a node's metadata", () => {
    nodeToMetadata(node, true);
    expect(node.metadata).toEqual({ meta1: "Some metadata" });
  });
  test("metadataDictToNode should reconstructs node and remove text (except embedding)", () => {
    const metadata = nodeToMetadata(node, true);
    const newNode = metadataDictToNode(metadata);
    expect(newNode).toBeInstanceOf(Document);
    expect(newNode.type).toBe(ObjectType.DOCUMENT);
    expect(newNode.metadata).toEqual({ meta1: "Some metadata" });
    expect(() => newNode.getEmbedding()).toThrow();
    expect(newNode.getContent(MetadataMode.NONE)).toEqual("");
  });
  test("metadataDictToNode should reconstructs node (except embedding)", () => {
    const metadata = nodeToMetadata(node, false);
    const newNode = metadataDictToNode(metadata);
    expect(newNode).toBeInstanceOf(Document);
    expect(newNode.type).toBe(ObjectType.DOCUMENT);
    expect(newNode.metadata).toEqual({ meta1: "Some metadata" });
    expect(newNode.getContent(MetadataMode.NONE)).toEqual("text");
    expect(() => newNode.getEmbedding()).toThrow();
  });
  test("metadataDictToNode should preserve node subclass across roundtrip", () => {
    const textNode = new TextNode({ text: "chunk" });
    const roundtrippedText = metadataDictToNode(nodeToMetadata(textNode));
    expect(roundtrippedText).toBeInstanceOf(TextNode);
    expect(roundtrippedText).not.toBeInstanceOf(Document);
    expect(roundtrippedText.type).toBe(ObjectType.TEXT);

    const indexNode = new IndexNode({ text: "summary", indexId: "idx-1" });
    const roundtrippedIndex = metadataDictToNode(nodeToMetadata(indexNode));
    expect(roundtrippedIndex).toBeInstanceOf(IndexNode);
    expect(roundtrippedIndex.type).toBe(ObjectType.INDEX);
    expect((roundtrippedIndex as IndexNode).indexId).toBe("idx-1");

    const imageNode = new ImageNode({
      text: "caption",
      image: "https://example.com/image.png",
    });
    const roundtrippedImage = metadataDictToNode(nodeToMetadata(imageNode));
    expect(roundtrippedImage).toBeInstanceOf(ImageNode);
    expect(roundtrippedImage).not.toBeInstanceOf(ImageDocument);
    expect(roundtrippedImage.type).toBe(ObjectType.IMAGE);
    expect((roundtrippedImage as ImageNode).image).toBe(
      "https://example.com/image.png",
    );

    const imageDoc = new ImageDocument({
      text: "doc caption",
      image: "https://example.com/doc.png",
    });
    const roundtrippedImageDoc = metadataDictToNode(nodeToMetadata(imageDoc));
    expect(roundtrippedImageDoc).toBeInstanceOf(ImageDocument);
    expect(roundtrippedImageDoc.type).toBe(ObjectType.IMAGE_DOCUMENT);
    expect((roundtrippedImageDoc as ImageDocument).image).toBe(
      "https://example.com/doc.png",
    );
  });
  test("metadataDictToNode should default to TextNode when _node_type is unknown", () => {
    const metadata = nodeToMetadata(new TextNode({ text: "legacy" }));
    delete metadata._node_type;
    const restored = metadataDictToNode(metadata);
    expect(restored).toBeInstanceOf(TextNode);
    expect(restored).not.toBeInstanceOf(Document);
    expect(restored.type).toBe(ObjectType.TEXT);
  });
  test("metadataDictToNode should not allow deep metadata if flatMetadata is true", () => {
    node.metadata = { meta: { meta: "meta" } };
    expect(() => nodeToMetadata(node, false, "text", true)).toThrow();
  });
  test("metadataDictToNode should throw an error when node content not found in metadata", () => {
    const faultyMetadata = {
      _node_type: "IndexNode",
    };
    expect(() => {
      metadataDictToNode(faultyMetadata);
    }).toThrow();
  });
});
