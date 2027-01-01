#[path = "support/rollout_feedback.rs"]
mod rollout_feedback;

use std::io::ErrorKind;

use rollout_feedback::Feedback;

#[test]
fn repeats_a_selected_id_and_validates_the_final_selection_without_feedback() {
    let mut feedback = Feedback::new();
    assert_eq!(feedback.input(0).unwrap(), 0);
    feedback.selected(0, 42).unwrap();
    assert_eq!(feedback.input(1).unwrap(), 42);
    feedback.selected(1, 42).unwrap();
    assert_eq!(feedback.input(2).unwrap(), 42);

    assert_eq!(
        feedback.selected(2, 151_936).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(feedback.input(2).unwrap(), 42);
    assert_eq!(
        feedback.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );

    feedback.selected(2, 151_935).unwrap();
    feedback.finish().unwrap();
    assert!(feedback.input(3).is_err());
    assert!(feedback.selected(3, 0).is_err());
    feedback.finish().unwrap();
}

#[test]
fn rejects_skipped_duplicate_and_out_of_range_positions_without_advancing() {
    let mut feedback = Feedback::new();
    for position in [1, 2, 3, usize::MAX] {
        assert_eq!(
            feedback.input(position).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            feedback.selected(position, 0).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        feedback.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    assert_eq!(feedback.input(0).unwrap(), 0);
    assert!(feedback.selected(0, u32::MAX).is_err());
    assert_eq!(feedback.input(0).unwrap(), 0);

    feedback.selected(0, 151_935).unwrap();
    assert!(feedback.input(0).is_err());
    assert!(feedback.selected(0, 0).is_err());
    assert!(feedback.selected(2, 0).is_err());
    assert_eq!(feedback.input(1).unwrap(), 151_935);

    feedback.selected(1, 0).unwrap();
    assert_eq!(feedback.input(2).unwrap(), 0);
    feedback.selected(2, 0).unwrap();
    feedback.finish().unwrap();
}
