from __future__ import annotations

import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Define a comprehensive contraction dictionary.
# Since lowercase conversion is performed first, contractions are mapped in lowercase.
CONTRACTION_MAP = {
    "ain't": "am not",
    "aren't": "are not",
    "can't": "cannot",
    "can't've": "cannot have",
    "'cause": "because",
    "could've": "could have",
    "couldn't": "could not",
    "couldn't've": "could not have",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hadn't've": "had not have",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would",
    "he'd've": "he would have",
    "he'll": "he will",
    "he'll've": "he will have",
    "he's": "he is",
    "how'd": "how did",
    "how'd'y": "how do you",
    "how'll": "how will",
    "how's": "how is",
    "i'd": "i would",
    "i'd've": "i would have",
    "i'm": "i am",
    "i've": "i have",
    "isn't": "is not",
    "it'd": "it would",
    "it'd've": "it would have",
    "it'll": "it will",
    "it'll've": "it will have",
    "it's": "it is",
    "let's": "let us",
    "ma'am": "madam",
    "mayn't": "may not",
    "might've": "might have",
    "mightn't": "might not",
    "mightn't've": "might not have",
    "must've": "must have",
    "mustn't": "must not",
    "mustn't've": "must not have",
    "needn't": "need not",
    "needn't've": "need not have",
    "o'clock": "of the clock",
    "oughtn't": "ought not",
    "oughtn't've": "ought not have",
    "shan't": "shall not",
    "sha'n't": "shall not",
    "shan't've": "shall not have",
    "she'd": "she would",
    "she'd've": "she would have",
    "she'll": "she will",
    "she'll've": "she will have",
    "she's": "she is",
    "should've": "should have",
    "shouldn't": "should not",
    "shouldn't've": "should not have",
    "so've": "so have",
    "so's": "so is",
    "that'd": "that would",
    "that'd've": "that would have",
    "that's": "that is",
    "there'd": "there would",
    "there'd've": "there would have",
    "there's": "there is",
    "they'd": "they would",
    "they'd've": "they would have",
    "they'll": "they will",
    "they'll've": "they will have",
    "they're": "they are",
    "they've": "they have",
    "to've": "to have",
    "wasn't": "was not",
    "we'd": "we would",
    "we'd've": "we would have",
    "we'll": "we will",
    "we'll've": "we will have",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what'll": "what will",
    "what'll've": "what will have",
    "what're": "what are",
    "what's": "what is",
    "what've": "what have",
    "when's": "when is",
    "when've": "when have",
    "where'd": "where did",
    "where's": "where is",
    "where've": "where have",
    "who'll": "who will",
    "who'll've": "who will have",
    "who's": "who is",
    "who've": "who have",
    "why's": "why is",
    "why've": "why have",
    "will've": "will have",
    "won't": "will not",
    "won't've": "will not have",
    "would've": "would have",
    "wouldn't": "would not",
    "wouldn't've": "would not have",
    "y'all": "you all",
    "y'all'd": "you all would",
    "y'all'd've": "you all would have",
    "y'all're": "you all are",
    "y'all've": "you all have",
    "you'd": "you would",
    "you'd've": "you would have",
    "you'll": "you will",
    "you'll've": "you will have",
    "you're": "you are",
    "you've": "you have",
}


class TextPreprocessor:
    """A configurable text preprocessor that performs standard NLP preprocessing steps.

    The preprocessing pipeline applies the following transformations in order:
    1. Lowercase conversion
    2. Contraction / apostrophe expansion
    3. Punctuation and special character removal
    4. Tokenization
    5. Lemmatization (using POS-tagging for highest accuracy)
    6. Stop words removal (optional; disabled by default for summarization tasks)
    """

    def __init__(
        self,
        lowercase: bool = True,
        expand_contractions: bool = True,
        remove_punctuation: bool = True,
        tokenize: bool = True,
        lemmatize: bool = True,
        remove_stopwords: bool = False,
        return_string: bool = True,
    ) -> None:
        """Initializes the preprocessor with the specified configuration.

        Args:
            lowercase: Whether to convert text to lowercase.
            expand_contractions: Whether to expand contractions.
            remove_punctuation: Whether to remove punctuation and special characters.
            tokenize: Whether to tokenize the text.
            lemmatize: Whether to lemmatize words to their base form.
            remove_stopwords: Whether to remove stop words (default: False).
            return_string: Whether to return a space-joined string instead of a list of tokens.
        """
        self.lowercase = lowercase
        self.expand_contractions = expand_contractions
        self.remove_punctuation = remove_punctuation
        self.tokenize = tokenize
        self.lemmatize = lemmatize
        self.remove_stopwords = remove_stopwords
        self.return_string = return_string

        self._resources_ensured = False
        self.lemmatizer = None
        self.stop_words = None

        # Pre-compile contraction patterns for faster execution
        self.contraction_patterns = [
            (
                re.compile(
                    r"(?:\b|(?<=[\s]))" + re.escape(contraction) + r"\b",
                    re.IGNORECASE,
                ),
                expansion,
            )
            for contraction, expansion in CONTRACTION_MAP.items()
        ]

    def _ensure_resources(self) -> None:
        """Downloads required NLTK resources dynamically if they are not already cached."""
        if self._resources_ensured:
            return

        resources = {
            "tokenizers/punkt": "punkt",
            "tokenizers/punkt_tab": "punkt_tab",
            "corpora/wordnet": "wordnet",
            "corpora/omw-1.4": "omw-1.4",
            "taggers/averaged_perceptron_tagger": "averaged_perceptron_tagger",
            "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
        }

        if self.remove_stopwords:
            resources["corpora/stopwords"] = "stopwords"

        for path, name in resources.items():
            try:
                nltk.data.find(path)
            except LookupError:
                print(f"Downloading NLTK resource '{name}'...")
                nltk.download(name, quiet=True)

        self.lemmatizer = WordNetLemmatizer()

        if self.remove_stopwords:
            from nltk.corpus import stopwords
            self.stop_words = set(stopwords.words("english"))

        self._resources_ensured = True

    def _get_wordnet_pos(self, treebank_tag: str) -> str:
        """Maps Penn Treebank POS tags to WordNet POS tags for lemmatization."""
        if treebank_tag.startswith("J"):
            return wordnet.ADJ
        elif treebank_tag.startswith("V"):
            return wordnet.VERB
        elif treebank_tag.startswith("R"):
            return wordnet.ADV
        else:
            return wordnet.NOUN

    def _expand_contractions(self, text: str) -> str:
        """Expands contractions and apostrophes in the text."""
        # Standardize curly apostrophes to straight ones
        text = text.replace("’", "'").replace("‘", "'")

        for pattern, expansion in self.contraction_patterns:
            text = pattern.sub(expansion, text)
        return text

    def _remove_punctuation(self, text: str) -> str:
        """Removes punctuation and special characters from the text, retaining spaces."""
        # Replace non-alphanumeric and non-space characters with an empty string
        text = re.sub(r"[^\w\s]", "", text)
        # Normalize whitespace (replace multiple spaces with a single space)
        return re.sub(r"\s+", " ", text).strip()

    def preprocess(self, text: str) -> str | list[str]:
        """Runs the configured preprocessing pipeline on the input text.

        Args:
            text: The raw input string.

        Returns:
            The preprocessed string or list of tokens.
        """
        if not isinstance(text, str) or not text.strip():
            return "" if self.return_string else []

        # 1. Convert all text to lowercase
        if self.lowercase:
            text = text.lower()

        # 2. Expand contractions/apostrophes
        if self.expand_contractions:
            text = self._expand_contractions(text)

        # 3. Remove punctuation and special characters
        if self.remove_punctuation:
            text = self._remove_punctuation(text)

        # 4. Perform tokenization
        # If lemmatization or stop words removal is active, we must tokenize the text
        needs_tokenization = self.tokenize or self.lemmatize or self.remove_stopwords

        if needs_tokenization:
            self._ensure_resources()
            tokens = nltk.word_tokenize(text)

            # 5. Lemmatize words
            if self.lemmatize:
                # Run POS tagging to ensure lemmatizer knows if word is verb, noun, adj, etc.
                pos_tags = nltk.pos_tag(tokens)
                tokens = [
                    self.lemmatizer.lemmatize(token, self._get_wordnet_pos(tag))
                    for token, tag in pos_tags
                ]

            # 6. Remove stop words
            # NOTE on Stop Words removal in Summarization tasks:
            # Downstream models in this project include sequence-to-sequence models (BART, Pegasus, T5)
            # and graph-based extractive rankers (LexRank, TextRank).
            # - Abstractive transformer models need full grammatical sentences to understand syntax and generate coherent text.
            # - Extractive summarizers select whole sentences to display to users. Stripping stop words degrades readability.
            # Thus, we default remove_stopwords to False.
            if self.remove_stopwords:
                tokens = [token for token in tokens if token not in self.stop_words]

            # Reconstruct the string if requested or if tokenization was only an intermediate step
            if self.return_string or not self.tokenize:
                return " ".join(tokens)
            else:
                return tokens

        return text


def clean_whitespace_and_newlines(text: str) -> str:
    """Cleans extra spaces and excessive newlines while preserving document sentence structure.

    Designed for extractive summarizers like LexRank and TextRank which require full
    sentences, punctuation, and casing to perform sentence segmentation and ranking.

    Args:
        text: The raw input string.

    Returns:
        Cleaned text string with normalized whitespace and newlines.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    # Collapse multiple horizontal spaces and tabs into a single space
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Rejoin lines while collapsing excessive empty line breaks
    text_clean = "\n".join(line for line in lines if line)
    # Standardize multiple newline sequences if any remain
    return re.sub(r"\n{3,}", "\n\n", text_clean)

