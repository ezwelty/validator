"""Tests for custom check constructors."""
import inspect

import pandas as pd

from validator import Check, register_check


def test_check_parameters_named_like_metadata() -> None:
    """Keep function arguments separate from the check message and tag."""

    @register_check(message='Expected {message}', tag='default')
    def matches(
        s: pd.Series, *, message: str, tag: str, message_: str = ''
    ) -> pd.Series:
        return s.eq(message + tag + message_)

    try:
        check = Check.matches(message='a', tag='b')
        result = check(pd.Series(['ab', 'c']))
        assert result.valid.tolist() == [True, False]
        assert result.message == 'Expected a'
        assert check.message == 'Expected {message}'
        assert check.tag == 'default'
        assert check.serialize() == {
            'name': 'matches',
            'params': {'message': 'a', 'tag': 'b', 'message_': ''},
        }

        signature = inspect.signature(Check.matches)
        assert signature.parameters['message__'].default == 'Expected {message}'
        custom = Check.matches('a', 'b', 'c', message__='Mismatch', tag_='error')
        assert custom.message == 'Mismatch'
        assert custom.tag == 'error'
        assert Check.deserialize(**custom.serialize()) == custom
    finally:
        del Check.matches
