from argument import parser
from util.starter import Starter

args = parser.parse_args()
starter = Starter(args)
starter.start()