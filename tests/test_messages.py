"""Tests for custom and per-element check messages."""
import numpy as np
import pandas as pd
import pytest

from validator import Check, Column, Schema, Table, Tables


def test_scalar_string_result_fails_with_custom_message() -> None:
    """A non-empty string result fails with that message."""
    check = Check(lambda s: 'custom failure', message='default failure')
    result = check(pd.Series([1, 2]))
    assert result.code == 'fail'
    assert result.valid is False
    assert result.message == 'custom failure'


def test_empty_string_result_passes() -> None:
    """An empty string scalar result passes."""
    check = Check(lambda s: '', message='default failure')
    result = check(pd.Series([1, 2]))
    assert result.code == 'pass'
    assert result.valid is True
    assert result.message is None


def test_series_string_results_produce_per_element_messages() -> None:
    """A string Series fails non-empty entries and keeps their messages."""
    def check_values(s: pd.Series) -> pd.Series:
        return pd.Series(
            ['' if v >= 0 else f'Negative value: {v}' for v in s],
            index=s.index,
        )

    s = pd.Series([1, -2, 3, -4], index=['a', 'b', 'c', 'd'])
    result = Check(check_values, message='fallback')(s)
    assert result.code == 'fail'
    assert result.row == ['b', 'd']
    assert result.value == [-2, -4]
    assert result.message == ['Negative value: -2', 'Negative value: -4']


def test_series_all_empty_or_none_passes() -> None:
    """A string/NA Series with no non-empty messages passes."""
    check = Check(lambda s: pd.Series(['', None, pd.NA], index=s.index))
    result = check(pd.Series([1, 2, 3]))
    assert result.code == 'pass'
    assert result.message is None


def test_series_mixed_bool_and_string() -> None:
    """A mixed bool/None/str Series supports per-element messages and skips."""
    def check_mixed(s: pd.Series) -> pd.Series:
        return pd.Series([True, False, 'bad value', None, ''], index=s.index)

    s = pd.Series([10, 20, 30, 40, 50])
    result = Check(check_mixed, message='fallback')(s)
    assert result.code == 'fail'
    assert result.row == [1, 2]
    assert result.value == [20, 30]
    assert result.message == [None, 'bad value']


def test_dict_string_results_for_tables_and_columns() -> None:
    """Dict results with string values fail keys mapped to non-empty strings."""
    dfs = {'a': pd.DataFrame({'x': [1]}), 'b': pd.DataFrame({'x': [2]})}
    check = Check(lambda dfs: {'a': True, 'b': 'Missing required row'})
    result = check(dfs)
    assert result.code == 'fail'
    assert result.table == ['b']
    assert result.message == ['Missing required row']

    df = pd.DataFrame({'x': [1], 'y': [2]})
    col_check = Check(lambda df: {'x': '', 'y': 'Bad column'}, axis='column')
    col_result = col_check(df)
    assert col_result.code == 'fail'
    assert col_result.column == ['y']
    assert col_result.message == ['Bad column']


def test_dict_pure_bool_uses_default_check_message() -> None:
    """Pure bool dicts keep using Check.message unchanged."""
    dfs = {'a': pd.DataFrame(), 'b': pd.DataFrame()}
    check = Check(lambda dfs: {'a': True, 'b': False}, message='Table invalid')
    result = check(dfs)
    assert result.code == 'fail'
    assert result.table == ['b']
    assert result.message == 'Table invalid'


def test_tuple_with_string_result_and_transformed_output() -> None:
    """A check may return (string_result, transformed_output)."""
    def transform_and_check(s: pd.Series):
        return pd.Series(['', 'too small'], index=s.index), s * 10

    result = Check(transform_and_check)(pd.Series([1, 2]))
    assert result.code == 'fail'
    assert result.row == [1]
    assert result.message == ['too small']
    assert list(result.output) == [10, 20]


def test_report_to_dataframe_explode_aligns_per_element_messages() -> None:
    """Exploding a Report aligns row, value, and per-element messages."""
    def check_values(s: pd.Series) -> pd.Series:
        return s.map(lambda v: f'Invalid: {v}' if v < 0 else '')

    schema = Schema(
        {
            Table('t'): {
                Column('x'): [
                    Check(check_values, name='pos'),
                    Check(lambda s: s.lt(10), name='lt10', message='Not < 10'),
                ]
            }
        }
    )
    df = pd.DataFrame({'x': [-1, 5, -3, 20]})
    report = schema({'t': df})
    exploded = report.to_dataframe(explode=True).reset_index(drop=True)

    pos_rows = exploded[exploded['check'].map(lambda c: c.name) == 'pos']
    assert list(pos_rows['row']) == [0, 2]
    assert list(pos_rows['value']) == [-1, -3]
    assert list(pos_rows['message']) == ['Invalid: -1', 'Invalid: -3']

    lt10_rows = exploded[exploded['check'].map(lambda c: c.name) == 'lt10']
    assert list(lt10_rows['row']) == [3]
    assert list(lt10_rows['message']) == ['Not < 10']


def test_invalid_mixed_result_type_raises_value_error() -> None:
    """Non-bool/str/NA entries inside a string-containing Series fail loudly."""
    check = Check(lambda s: pd.Series(['bad', object()], index=s.index))
    with pytest.raises(ValueError, match='Test result cannot be cast'):
        check(pd.Series([1, 2]))


def test_report_explode_table_and_column_axis_messages() -> None:
    """Exploding a Report aligns per-element messages on table and column axes."""
    dfs = {'a': pd.DataFrame({'x': [1]}), 'b': pd.DataFrame({'x': [2]})}
    table_schema = Schema(
        {
            Tables(): [
                Check(
                    lambda dfs: {'a': 'Err A', 'b': 'Err B'},
                    name='bad_tables',
                )
            ]
        }
    )
    table_df = table_schema(dfs).to_dataframe(explode=True).reset_index(drop=True)
    assert list(table_df['table']) == ['a', 'b']
    assert list(table_df['message']) == ['Err A', 'Err B']

    col_df = pd.DataFrame({'x': [1], 'y': [2], 'z': [3]})
    col_schema = Schema(
        {
            Table('t'): [
                Check(
                    lambda df: {'x': 'Err X', 'y': '', 'z': 'Err Z'},
                    axis='column',
                    name='bad_cols',
                )
            ]
        }
    )
    exploded_cols = (
        col_schema({'t': col_df}).to_dataframe(explode=True).reset_index(drop=True)
    )
    assert list(exploded_cols['column']) == ['x', 'z']
    assert list(exploded_cols['message']) == ['Err X', 'Err Z']


def test_duplicate_index_labels_align_row_value_and_message() -> None:
    """Duplicate index labels stay aligned 1:1 across row, value, and message."""
    s = pd.Series([10, 20, 30], index=['dup', 'dup', 'other'])
    check = Check(
        lambda s: pd.Series([True, 'err1', 'err2'], index=s.index),
        name='dup_check',
    )
    report = Schema({Column(): [check]})(s)
    result = report.results[0]
    assert result.row == ['dup', 'other']
    assert result.value == [20, 30]
    assert result.message == ['err1', 'err2']

    exploded = report.to_dataframe(explode=True).reset_index(drop=True)
    assert list(exploded['row']) == ['dup', 'other']
    assert list(exploded['value']) == [20, 30]
    assert list(exploded['message']) == ['err1', 'err2']


def test_series_mixed_numpy_bool_and_string() -> None:
    """Mixed Series containing numpy.bool_ values coerce cleanly."""
    s = pd.Series([1, 2, 3, 4])
    check = Check(
        lambda s: pd.Series(
            [np.bool_(True), np.bool_(False), 'bad value', ''], index=s.index
        )
    )
    result = check(s)
    assert result.code == 'fail'
    assert result.row == [1, 2]
    assert result.value == [2, 3]
    assert result.message == [None, 'bad value']
