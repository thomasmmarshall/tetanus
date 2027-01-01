//! Borrowed views for a manifest-verified Qwen3 1.7B first-token diagnostic.
use super::*;

pub(in crate::inspect) struct Weight<'a> {
    pub(in crate::inspect) name: &'static str,
    pub(in crate::inspect) bytes: &'a [u8],
    pub(in crate::inspect) packed: Option<PackedShape>,
}

impl<'a> Weight<'a> {
    pub(super) fn new(name: &'static str, view: PackedView<'a>) -> io::Result<Self> {
        let packed = if name.ends_with("_gain") {
            if view.encoding() != PackedType::F32
                || view
                    .bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|&x| !f32::from_le_bytes(x).is_finite())
            {
                return Err(invalid(format!("{name}: expected finite F32 gain")));
            }
            None
        } else {
            Some(packed(view)?)
        };
        Ok(Self {
            name,
            bytes: view.bytes(),
            packed,
        })
    }
}

pub(in crate::inspect) struct Weights<'a> {
    pub(in crate::inspect) embedding: Weight<'a>,
    pub(in crate::inspect) layers: Vec<[Weight<'a>; 11]>,
    pub(in crate::inspect) final_gain: Weight<'a>,
    pub(in crate::inspect) output_weight: Weight<'a>,
}

impl<'a> Weights<'a> {
    /// The caller must verify the manifest and parse this same file first.
    pub(in crate::inspect) fn new(file: &'a [u8], header: &Header) -> io::Result<Self> {
        let descriptor = Descriptor::from_header(header)?;
        Self::bind(&descriptor, |i| {
            PackedView::from_tensor(file, &header.tensors[i])
        })
    }

    fn bind(
        d: &Descriptor,
        tensor: impl Fn(usize) -> io::Result<PackedView<'a>>,
    ) -> io::Result<Self> {
        check_geometry(d, true)?;
        if d.context != 40_960 || d.embedding == d.output {
            return Err(invalid(
                "expected pinned context and independent output.weight",
            ));
        }
        let table = tensor(d.embedding)?;
        let output = tensor(d.output)?;
        if table.encoding() != PackedType::Q4K || output.encoding() != PackedType::Q6K {
            return Err(invalid("expected Q4_K embedding and Q6_K output"));
        }
        let row = table
            .row(0)
            .ok_or_else(|| invalid("missing embedding row zero"))?;
        let embedding = Weight::new(
            "embedding",
            PackedView::new(
                row,
                0,
                1,
                table.k(),
                table.row_payload_bytes(),
                table.encoding(),
            )?,
        )?;
        let mut layers = Vec::with_capacity(d.layers.len());
        for indices in &d.layers {
            let group = ROLE_NAMES
                .into_iter()
                .zip(indices)
                .map(|(name, &index)| Weight::new(name, tensor(index)?))
                .collect::<io::Result<Vec<_>>>()?;
            layers.push(
                group
                    .try_into()
                    .map_err(|_| invalid("wrong block weight count"))?,
            );
        }
        Ok(Self {
            embedding,
            layers,
            final_gain: Weight::new("final_gain", tensor(d.output_norm)?)?,
            output_weight: Weight::new("output_weight", output)?,
        })
    }
}

#[test]
fn borrowed_groups_keep_numeric_order_and_separate_globals() {
    // Descriptor construction already checks complete tensor dimensions.
    // Use tiny, uniquely tagged rows here to isolate the directory mapping.
    let mut d = Descriptor {
        context: 40960,
        hidden: 2048,
        intermediate: 6144,
        vocabulary: 151936,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        rms_epsilon: 1e-6,
        rope_base: 1_000_000.0,
        embedding: 0,
        output: 1,
        output_norm: 2,
        layers: (0..28)
            .map(|l| std::array::from_fn(|r| 3 + 11 * l + r))
            .collect(),
    };
    let mut bytes = vec![[0u8; 288]; 311];
    for (i, row) in bytes.iter_mut().enumerate() {
        row[..4].copy_from_slice(&(i as u32).to_le_bytes());
    }
    let tensor = |i: usize| {
        let (n, k, stride, kind) = match i {
            0 => (2, 256, 144, PackedType::Q4K),
            1 => (1, 256, 210, PackedType::Q6K),
            2 => (1, 1, 4, PackedType::F32),
            _ if matches!((i - 3) % 11, 0 | 4 | 5 | 7) => (1, 1, 4, PackedType::F32),
            _ => (1, 256, 144, PackedType::Q4K),
        };
        PackedView::new(&bytes[i], 0, n, k, stride, kind)
    };
    let weights = Weights::bind(&d, tensor).unwrap();
    assert_eq!(weights.embedding.bytes.len(), 144);
    assert_eq!(weights.output_weight.name, "output_weight");
    assert_eq!(weights.output_weight.bytes.len(), 210);
    assert_eq!(weights.final_gain.name, "final_gain");
    assert!(weights.final_gain.packed.is_none());
    assert_eq!(weights.layers.len(), 28);
    for (l, group) in weights.layers.iter().enumerate() {
        for (r, w) in group.iter().enumerate() {
            assert_eq!(w.name, ROLE_NAMES[r]);
            assert_eq!(w.bytes.as_ptr(), bytes[3 + l * 11 + r].as_ptr());
        }
    }
    d.context -= 1;
    assert!(Weights::bind(&d, tensor).is_err());
    d.context += 1;
    d.output = d.embedding;
    assert!(Weights::bind(&d, tensor).is_err());
    let nan = f32::NAN.to_le_bytes();
    assert!(
        Weight::new(
            "final_gain",
            PackedView::new(&nan, 0, 1, 1, 4, PackedType::F32).unwrap()
        )
        .is_err()
    );
}

#[test]
fn empty_directory_is_rejected_before_any_binding() {
    let header = Header {
        architecture: "qwen3".into(),
        block_count: Some(28),
        expert_count: None,
        expert_used_count: None,
        expert_shared_count: None,
        directory_end: 0,
        data_offset: 0,
        tensors: Vec::new(),
        integer_metadata: BTreeMap::new(),
        float32_metadata: BTreeMap::new(),
    };
    assert!(Weights::new(&[], &header).is_err());
}
