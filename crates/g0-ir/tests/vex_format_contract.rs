//! Compatibility tests for the pinned, independently published VeX writer.

mod tests {
    use vex_format::*;

    #[test]
    fn v2_header_points_past_the_complete_layout() {
        let doc = encode_network("Größe", &[], &[]).unwrap();
        assert_eq!(&doc[..16], b"VEXDOC\r\n\x02\0\0\0\0\0\0\0");
        let offset = u64::from_le_bytes(doc[16..24].try_into().unwrap()) as usize;
        let dot = "digraph \"Größe\" {\n}\n";
        assert_eq!(&doc[24..28], &(dot.len() as u32).to_le_bytes());
        assert_eq!(&doc[28..28 + dot.len()], dot.as_bytes());
        // Bounds, absent label/position, empty attributes, nodes, edges, clusters.
        assert_eq!(&doc[28 + dot.len()..offset], &[0; 50]);
        assert_eq!(&doc[offset..offset + 8], b"bplist00");
    }

    #[test]
    fn layout_matches_the_native_vex_writer() {
        let node = |y| Node {
            center: [50.0, y],
            size: [80.0, 40.0],
            attributes: Attributes::from([("shape".into(), "box".into())]),
        };
        let edge = Edge {
            from: 0,
            to: 1,
            attributes: Attributes::from([("label".into(), "µ".into())]),
            curve: [[50.0, 100.0], [50.0, 80.0], [50.0, 70.0], [50.0, 50.0]],
        };
        let doc = encode_network("Test", &[node(120.0), node(30.0)], &[edge]).unwrap();
        // GraphAnalysisFile.encode re-saved these two nodes and their edge.
        let start = 28 + u32::from_le_bytes(doc[24..28].try_into().unwrap()) as usize;
        let end = u64::from_le_bytes(doc[16..24].try_into().unwrap()) as usize;
        assert_eq!(
            &doc[start..end],
            include_bytes!("fixtures/network-v2.layout")
        );
    }

    #[test]
    fn rejects_invalid_text_endpoints_and_geometry() {
        assert!(encode_network("a\0b", &[], &[]).is_err());
        let edge = Edge {
            from: 0,
            to: 1,
            attributes: Attributes::new(),
            curve: [[0.0; 2]; 4],
        };
        assert!(encode_network("test", &[], &[edge]).is_err());
        let node = Node {
            center: [f64::NAN, 1.0],
            size: [10.0; 2],
            attributes: Attributes::new(),
        };
        assert!(encode_network("test", &[node], &[]).is_err());
    }
}
