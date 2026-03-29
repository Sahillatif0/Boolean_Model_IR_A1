import os
import re
from collections import defaultdict

TOKEN_PATTERN = re.compile(r'[A-Za-z0-9_]+')
PROXIMITY_PATTERN = re.compile(r'\s*([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*/\s*(\d+)\s*')
BOOLEAN_TOKEN_PATTERN = re.compile(r'\(|\)|\bAND\b|\bOR\b|\bNOT\b|[A-Za-z0-9_]+', flags=re.IGNORECASE)
BOOLEAN_OPERATOR_PATTERN = re.compile(r'\b(AND|OR|NOT)\b', flags=re.IGNORECASE)

class BooleanModel:
    def __init__(self, speeches_dir, stopwords_file):
        """
        Initialize Boolean Model
        :param speeches_dir: Directory containing speech files
        :param stopwords_file: Path to stopwords file
        """
        self.speeches_dir = speeches_dir
        self.inverted_index = defaultdict(set)
        self.positional_index = defaultdict(lambda: defaultdict(list))
        self.documents = {}
        self.all_docs = set()
        self.stopwords = set()
        self.term_aliases = {
            'afganistan': 'afghanistan',
            'wanted': 'want'
        }
        self.load_stopwords(stopwords_file)
        self.build_inverted_index()

    @staticmethod
    def _extract_doc_id(filename):
        return filename.replace('speech_', '').replace('.txt', '')

    @staticmethod
    def _remove_set_suffix(term):
        if term.endswith('_set') and len(term) > 4:
            return term[:-4]
        return term

    @staticmethod
    def _is_proximity_format(query):
        return PROXIMITY_PATTERN.fullmatch(query) is not None
        
    def load_stopwords(self, stopwords_file):
        """Load stopwords from file"""
        with open(stopwords_file, 'r') as f:
            for line in f:
                word = line.strip().lower()
                if word:
                    self.stopwords.add(word)
    
    def tokenize(self, text):
        """Tokenize text into words"""
        return TOKEN_PATTERN.findall(text.lower())

    def normalize_term(self, term):
        """Normalize terms for indexing/querying."""
        normalized = term.lower().strip()
        if not normalized:
            return ''

        normalized = self.term_aliases.get(normalized, normalized)

        normalized = self.simple_stem(normalized)

        return normalized

    def simple_stem(self, term):
        if len(term) <= 3:
            return term

        if term.endswith('ies') and len(term) > 4:
            return term[:-3] + 'y'

        for suffix in ('ing', 'es', 's'):
            if term.endswith(suffix) and len(term) > len(suffix) + 2:
                stemmed = term[:-len(suffix)]
                if len(stemmed) >= 2 and stemmed[-1] == stemmed[-2]:
                    stemmed = stemmed[:-1]
                return stemmed

        return term
    
    def preprocess(self, text):
        """Preprocess text: tokenize and remove stopwords"""
        tokens = self.tokenize(text)
        normalized_tokens = [self.normalize_term(token) for token in tokens]
        # Filter out stopwords
        filtered_tokens = [word for word in normalized_tokens if word and word not in self.stopwords]
        return filtered_tokens
    
    def build_inverted_index(self):
        """Build inverted index from all speech documents"""
        speech_files = sorted(f for f in os.listdir(self.speeches_dir) if f.endswith('.txt'))
        
        for speech_file in speech_files:
            doc_id = self._extract_doc_id(speech_file)
            filepath = os.path.join(self.speeches_dir, speech_file)
            
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            
            self.documents[doc_id] = text
            self.all_docs.add(doc_id)
            
            raw_terms = [self.normalize_term(token) for token in self.tokenize(text)]
            for position, term in enumerate(raw_terms):
                if not term:
                    continue
                self.positional_index[term][doc_id].append(position)
                if term not in self.stopwords:
                    self.inverted_index[term].add(doc_id)

    def resolve_term_docs(self, term):
        """Resolve a query term to matching document IDs."""
        clean_term = term.lower().strip()
        if not clean_term:
            return set()

        clean_term = self._remove_set_suffix(clean_term)

        clean_term = self.normalize_term(clean_term)

        if not clean_term or clean_term in self.stopwords:
            return set()

        return set(self.inverted_index.get(clean_term, set()))

    def handle_proximity_query(self, query):
        """Handle proximity query format: term1 term2 /k"""
        match = PROXIMITY_PATTERN.fullmatch(query)
        if not match:
            return set()

        term1 = match.group(1).lower()
        term2 = match.group(2).lower()
        max_distance = int(match.group(3))

        term1 = self._remove_set_suffix(term1)
        term2 = self._remove_set_suffix(term2)

        term1 = self.normalize_term(term1)
        term2 = self.normalize_term(term2)

        if not term1 or not term2 or term1 in self.stopwords or term2 in self.stopwords:
            return set()

        candidate_docs = self.inverted_index.get(term1, set()) & self.inverted_index.get(term2, set())
        results = set()

        for doc_id in candidate_docs:
            positions1 = self.positional_index[term1][doc_id]
            positions2 = self.positional_index[term2][doc_id]
            pointer1 = 0
            pointer2 = 0

            while pointer1 < len(positions1) and pointer2 < len(positions2):
                pos1 = positions1[pointer1]
                pos2 = positions2[pointer2]

                if 0 < (pos2 - pos1) and ((pos2 - pos1 - 1) == max_distance):
                    results.add(doc_id)
                    break

                if pos1 < pos2:
                    pointer1 += 1
                else:
                    pointer2 += 1

        return results

    def tokenize_boolean_query(self, query):
        """Tokenize boolean query into operators, parentheses, and operands."""
        return BOOLEAN_TOKEN_PATTERN.findall(query)

    def to_postfix(self, tokens):
        """Convert boolean tokens to postfix notation (Shunting-yard)."""
        precedence = {'NOT': 3, 'AND': 2, 'OR': 1}
        associativity = {'NOT': 'right', 'AND': 'left', 'OR': 'left'}

        output = []
        operator_stack = []

        for token in tokens:
            upper_token = token.upper()

            if token == '(':
                operator_stack.append(token)
            elif token == ')':
                while operator_stack and operator_stack[-1] != '(':
                    output.append(operator_stack.pop())
                if not operator_stack or operator_stack[-1] != '(':
                    raise ValueError("Unmatched parentheses in query")
                operator_stack.pop()
            elif upper_token in precedence:
                while operator_stack and operator_stack[-1] != '(':
                    top = operator_stack[-1]
                    top_upper = top.upper()
                    if top_upper not in precedence:
                        break

                    current_prec = precedence[upper_token]
                    top_prec = precedence[top_upper]

                    if (
                        associativity[upper_token] == 'left' and current_prec <= top_prec
                    ) or (
                        associativity[upper_token] == 'right' and current_prec < top_prec
                    ):
                        output.append(operator_stack.pop())
                    else:
                        break

                operator_stack.append(upper_token)
            else:
                output.append(token)

        while operator_stack:
            op = operator_stack.pop()
            if op in ('(', ')'):
                raise ValueError("Unmatched parentheses in query")
            output.append(op)

        return output

    def evaluate_postfix(self, postfix_tokens):
        """Evaluate postfix boolean expression tokens."""
        stack = []

        for token in postfix_tokens:
            upper_token = token.upper()

            if upper_token == 'NOT':
                if not stack:
                    raise ValueError("Invalid query structure for NOT")
                operand = stack.pop()
                stack.append(self.all_docs - operand)
            elif upper_token in ('AND', 'OR'):
                if len(stack) < 2:
                    raise ValueError(f"Invalid query structure for {upper_token}")
                right = stack.pop()
                left = stack.pop()
                if upper_token == 'AND':
                    stack.append(left & right)
                else:
                    stack.append(left | right)
            else:
                stack.append(self.resolve_term_docs(token))

        if len(stack) != 1:
            raise ValueError("Invalid query structure")

        return stack[0]
    
    def parse_query(self, query):
        """
        Parse and evaluate boolean query
        :param query: Query string (e.g., "running", "actions AND wanted")
        :return: Set of document IDs matching the query
        """
        query = query.strip()

        if not query:
            return set()

        if self._is_proximity_format(query):
            return self.handle_proximity_query(query)
        
        # Handle single term queries
        if ' ' not in query:
            return self.resolve_term_docs(query)
        
        # Check if query contains boolean operators at word boundaries
        has_boolean_ops = bool(BOOLEAN_OPERATOR_PATTERN.search(query)) or '(' in query
        
        if has_boolean_ops:
            # Handle boolean queries
            return self.evaluate_boolean_query(query)
        else:
            # Treat as phrase query
            return self.handle_phrase_query(query)
    
    def is_phrase_query(self, query):
        """Check if query is a phrase query"""
        words = query.split()
        if len(words) >= 2:
            # If no boolean operators found, might be phrase
            if not any(op in query.upper() for op in ['AND', 'OR', 'NOT', '(', ')']):
                return True
        return False
    
    def handle_phrase_query(self, query):
        """
        Handle phrase queries ("Hillary Clinton")
        All words in phrase must be present in document
        """
        raw_terms = self.tokenize(query)
        phrase_terms = [self.normalize_term(term) for term in raw_terms]
        phrase_terms = [term for term in phrase_terms if term and term not in self.stopwords]
        
        if not phrase_terms:
            return set()
        
        # Collect documents containing all terms
        result_docs = set(self.all_docs)
        
        for term in phrase_terms:
            result_docs &= self.inverted_index.get(term, set())
        
        # Verify exact ordered phrase adjacency using positional index
        result_set = set()
        
        for doc_id in result_docs:
            positions_lists = [self.positional_index[term][doc_id] for term in phrase_terms]
            first_positions = positions_lists[0]

            for start_pos in first_positions:
                is_match = True
                for offset, term_positions in enumerate(positions_lists[1:], start=1):
                    if (start_pos + offset) not in term_positions:
                        is_match = False
                        break

                if is_match:
                    result_set.add(doc_id)
                    break
        
        return result_set if result_set else result_docs

    def evaluate_boolean_query(self, query):
        """Evaluate boolean query with AND, OR, NOT operators"""
        tokens = self.tokenize_boolean_query(query)
        postfix = self.to_postfix(tokens)
        return self.evaluate_postfix(postfix)
    
    def search(self, query):
        """Execute search query and return sorted document IDs"""
        result = self.parse_query(query)
        return sorted(result, key=lambda x: int(x))
    
    def batch_search(self, queries):
        """Execute multiple queries"""
        results = {}
        for query_text in queries:
            cleaned_query = query_text.strip()
            if cleaned_query:
                results[cleaned_query] = self.search(cleaned_query)
        return results


def parse_queries_file(queries_text):
    """Extract query lines from the assignment query list file."""
    parsed_queries = []
    current_query = ""

    for raw_line in queries_text.split('\n'):
        line = raw_line.strip()
        if line and line.startswith('{'):
            continue

        if line and not line.startswith('{'):
            if current_query:
                parsed_queries.append(current_query)
            current_query = line

    if current_query:
        parsed_queries.append(current_query)

    return parsed_queries


def main():

    ir_path = os.path.dirname(os.path.abspath(__file__))
    speeches_dir = os.path.join(ir_path, "Trump Speechs")
    stopwords_file = os.path.join(ir_path, "Stopword-List.txt")
    queries_file = os.path.join(ir_path, "Querry List.txt")
    
    print("Initializing Boolean Model...")
    model = BooleanModel(speeches_dir, stopwords_file)
    print(f"Indexed {len(model.documents)} documents")
    print(f"Index size: {len(model.inverted_index)} unique terms\n")
    
    # Read queries from file
    with open(queries_file, 'r') as f:
        queries_text = f.read()
    
    queries = parse_queries_file(queries_text)
    
    all_results = {}
    for query in queries:
        if query.strip():
            results = model.search(query)
            all_results[query] = results
    
    # Save results to file
    output_file = os.path.join(ir_path, "query_results.txt")
    with open(output_file, 'w') as f:
        f.write("Boolean Model Query Results\n")
        f.write("=" * 100 + "\n\n")
        for query, results in all_results.items():
            f.write(f"Query: {query}\n")
            f.write(f"Results: {{{', '.join(repr(id) for id in results)}}}\n\n")
    
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
