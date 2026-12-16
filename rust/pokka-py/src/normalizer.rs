//! Compatibility functions for training code that supplies its own English lexicon.
use pokka_core::normalizer as core;
use pyo3::prelude::*;
use std::cell::RefCell;

#[pyfunction]
#[pyo3(signature=(text, language, *, en_known_words=None, variety=None, preserve_overrides=false))]
fn normalize_text(
    text: &str,
    language: &str,
    en_known_words: Option<&Bound<'_, PyAny>>,
    variety: Option<&str>,
    preserve_overrides: bool,
) -> PyResult<String> {
    // Query the Python set in place. Copying a full pronunciation dictionary
    // per training sentence would dominate normalization time.
    let error = RefCell::new(None);
    let normalized = core::normalize_text(
        text,
        language,
        |word| {
            let Some(words) = en_known_words else {
                return false;
            };
            words.contains(word).unwrap_or_else(|e| {
                *error.borrow_mut() = Some(e);
                false
            })
        },
        variety,
        preserve_overrides,
    );
    match error.into_inner() {
        Some(e) => Err(e),
        None => Ok(normalized),
    }
}

#[pyfunction]
fn clean_text(text: &str, language: &str) -> String {
    core::clean_text(text, language)
}

#[pyfunction]
#[pyo3(signature=(n,*,neg_word="negative"))]
fn en_int_to_words(n: i128, neg_word: &str) -> String {
    core::en_int_to_words(n, neg_word)
}
#[pyfunction]
#[pyo3(signature=(num_str,*,neg_word="negative"))]
fn en_decimal_to_words(num_str: &str, neg_word: &str) -> String {
    core::en_decimal_to_words(num_str, neg_word)
}
#[pyfunction]
fn en_digits_to_words(s: &str) -> String {
    core::en_digits_to_words(s)
}
#[pyfunction]
fn en_ordinal_to_words(n: i128) -> String {
    core::en_ordinal_to_words(n)
}
#[pyfunction]
fn en_year_to_words(year: i128) -> String {
    core::en_year_to_words(year)
}
#[pyfunction]
fn fr_int_to_words(n: i128) -> String {
    core::fr_int_to_words(n)
}
#[pyfunction]
fn fr_ordinal_to_words(n: i128, suffix: &str) -> String {
    core::fr_ordinal_to_words(n, suffix)
}
#[pyfunction]
fn fr_decimal_to_words(num_s: &str) -> String {
    core::fr_decimal_to_words(num_s)
}
#[pyfunction]
fn zh_int_to_words(n: i128) -> String {
    core::zh_int_to_words(n)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NORMALIZER_VERSION", core::NORMALIZER_VERSION)?;
    m.add_function(wrap_pyfunction!(normalize_text, m)?)?;
    m.add_function(wrap_pyfunction!(clean_text, m)?)?;
    m.add_function(wrap_pyfunction!(en_int_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(en_decimal_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(en_digits_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(en_ordinal_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(en_year_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(fr_int_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(fr_ordinal_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(fr_decimal_to_words, m)?)?;
    m.add_function(wrap_pyfunction!(zh_int_to_words, m)?)?;
    Ok(())
}
